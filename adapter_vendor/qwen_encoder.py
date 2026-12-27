# Vendored from https://github.com/ubaada/kimodo-qwen-adapter @ 9d78389a1478e1e622adf80adf9448e449cb5973
# (kimodo_qwen_encoder.py, declared Apache-2.0 in its README).
# Modified for ComfyUI-Kimodo-Qwen: local directories only (no hf_hub_download), base model path is
# passed in, LoRA key check added, q4/q8 quantization helpers removed, autocast device follows the input.
"""Qwen3-Embedding-0.6B + LoRA + MLP as a drop-in text encoder for Kimodo."""

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model, set_peft_model_state_dict
from safetensors.torch import load_file
from torch import nn
from transformers import AutoModel, AutoTokenizer


class KimodoProjector(nn.Module):
    """MLP mapping L2-normalized Qwen3-Embedding-0.6B (1024-d) into Kimodo LLM2Vec (4096-d)."""

    def __init__(self, in_dim: int = 1024, hidden_dim: int = 2048, out_dim: int = 4096, dropout: float = 0.05):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def last_token_pool(last_hidden_states: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    left_padding = attention_mask[:, -1].sum() == attention_mask.shape[0]
    if left_padding:
        return last_hidden_states[:, -1]
    sequence_lengths = attention_mask.sum(dim=1) - 1
    batch_size = last_hidden_states.shape[0]
    return last_hidden_states[torch.arange(batch_size, device=last_hidden_states.device), sequence_lengths]


class AutocastDenoiser(nn.Module):
    """Runs Kimodo's denoiser in autocast while returning fp32 for skeleton/diffusion math."""

    def __init__(self, inner: nn.Module, amp_dtype: torch.dtype):
        super().__init__()
        self.inner = inner
        self.amp_dtype = amp_dtype

    def forward(self, cfg_weight, x, *args, **kwargs):
        with torch.autocast(x.device.type, dtype=self.amp_dtype):
            out = self.inner(cfg_weight, x, *args, **kwargs)
        return out.float() if isinstance(out, torch.Tensor) else out


class QwenKimodoEncoder(nn.Module):
    """Drop-in replacement for kimodo.model.LLM2VecEncoder."""

    def __init__(self, backbone: nn.Module, tokenizer, projector: KimodoProjector, max_length: int = 256):
        super().__init__()
        self.max_length = max_length
        self.llm_dim = 4096
        self.tokenizer = tokenizer
        self.backbone = backbone
        self.projector = projector
        self.eval()
        for p in self.parameters():
            p.requires_grad = False

    @classmethod
    def from_local(cls, adapter_dir, base_dir, dtype: torch.dtype = torch.bfloat16) -> "QwenKimodoEncoder":
        adapter_dir = Path(adapter_dir)
        cfg = json.loads((adapter_dir / "config.json").read_text(encoding="utf-8"))
        sd = load_file(str(adapter_dir / "adapter.safetensors"))
        lora_sd = {k[len("lora."):]: v for k, v in sd.items() if k.startswith("lora.")}
        proj_sd = {k[len("projector."):]: v.float() for k, v in sd.items() if k.startswith("projector.")}

        tokenizer = AutoTokenizer.from_pretrained(str(base_dir), padding_side="left", local_files_only=True)
        backbone = AutoModel.from_pretrained(str(base_dir), dtype=dtype, local_files_only=True)
        backbone = get_peft_model(backbone, LoraConfig(**cfg["lora"]))
        result = set_peft_model_state_dict(backbone, lora_sd)
        missing = [k for k in result.missing_keys if "lora_" in k]
        if missing or result.unexpected_keys:
            raise RuntimeError(
                f"LoRA weights do not match the base model: {len(missing)} missing, "
                f"{len(result.unexpected_keys)} unexpected (e.g. {(missing or result.unexpected_keys)[:3]})"
            )
        backbone = backbone.merge_and_unload()

        projector = KimodoProjector(**cfg["projector"])
        projector.load_state_dict(proj_sd)
        return cls(backbone, tokenizer, projector, max_length=cfg.get("max_length", 256))

    def get_device(self):
        return next(self.projector.parameters()).device

    @torch.no_grad()
    def encode_raw(self, texts: list[str]) -> torch.Tensor:
        device = self.get_device()
        out = torch.zeros((len(texts), self.llm_dim), dtype=torch.float32, device=device)
        non_empty_idx = [i for i, t in enumerate(texts) if t.strip()]
        if not non_empty_idx:
            return out
        enc = self.tokenizer(
            [texts[i] for i in non_empty_idx],
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        ).to(device)
        hidden = self.backbone(**enc).last_hidden_state
        pooled = last_token_pool(hidden, enc["attention_mask"])
        pooled = F.normalize(pooled.float(), p=2, dim=-1)
        out[non_empty_idx] = self.projector(pooled)
        return out

    def forward(self, text):
        is_string = isinstance(text, str)
        if is_string:
            text = [text]
        encoded = self.encode_raw(text)[:, None, :]  # [B, 1, 4096]
        lengths = np.ones(len(encoded), dtype=int).tolist()
        if is_string:
            return encoded[0], lengths[0]
        return encoded, lengths
