# Parts follow nv-tlabs/kimodo load_model() and ubaada/kimodo-qwen-adapter (both Apache-2.0), rewritten for ComfyUI (see NOTICE).
"""Model loading and generation (imported lazily by nodes.py)."""

from pathlib import Path

import torch
from omegaconf import OmegaConf

from .adapter_vendor.qwen_encoder import AutocastDenoiser, QwenKimodoEncoder
from .kimodo_vendor.model.kimodo_model import Kimodo
from .kimodo_vendor.model.twostage_denoiser import TwostageDenoiser
from .kimodo_vendor.motion_rep import KimodoMotionRep
from .kimodo_vendor.skeleton import SOMASkeleton30

# config.yaml `_target_` strings -> vendored classes. Nothing else in a config can be instantiated.
TARGETS = {
    "kimodo.model.Kimodo": Kimodo,
    "kimodo.model.twostage_denoiser.TwostageDenoiser": TwostageDenoiser,
    "kimodo.motion_rep.KimodoMotionRep": KimodoMotionRep,
    "kimodo.skeleton.SOMASkeleton30": SOMASkeleton30,
}


def _build(node, **overrides):
    if isinstance(node, dict) and "_target_" in node:
        target = node["_target_"]
        if target not in TARGETS:
            raise ValueError(f"Unsupported model config target '{target}' (only Kimodo-SOMA-RP is supported).")
        kwargs = {k: _build(v) for k, v in node.items() if k != "_target_"}
        kwargs.update(overrides)
        return TARGETS[target](**kwargs)
    return node


class KimodoQwenBundle:
    """Kimodo motion model + Qwen text encoder. Lives on CPU until generate() moves it."""

    def __init__(self, model_dir, encoder_dir, adapter_dir, precision="bf16", device="auto", keep_on_gpu=False):
        model_dir = Path(model_dir)
        dtype = torch.bfloat16 if precision == "bf16" else torch.float32
        conf = OmegaConf.load(model_dir / "config.yaml")
        conf = OmegaConf.merge(conf, {"checkpoint_dir": model_dir.as_posix()})
        cfg = OmegaConf.to_container(conf, resolve=True)
        cfg.pop("checkpoint_dir")

        encoder = QwenKimodoEncoder.from_local(adapter_dir, encoder_dir, dtype=dtype)
        cfg["text_encoder"] = encoder
        model = _build(cfg, device="cpu")
        model.eval()
        model.output_skeleton  # create the lazy 77-joint skeleton now so that .to() moves it too

        if dtype != torch.float32:
            # parameters only: normalization stats and skeleton buffers stay fp32
            for p in model.denoiser.parameters():
                p.data = p.data.to(dtype)
            model.denoiser = AutocastDenoiser(model.denoiser, dtype)

        self.model = model
        self.precision = precision
        self.device_choice = device
        self.keep_on_gpu = keep_on_gpu

    def target_device(self):
        if self.device_choice == "cpu":
            return torch.device("cpu")
        import comfy.model_management as mm

        return mm.get_torch_device()

    def to(self, device):
        self.model.to(device)
        self.model.device = device
        return self

    def size_bytes(self):
        return sum(p.numel() * p.element_size() for p in self.model.parameters())

    def generate(self, prompt, num_frames, steps, seed, text_cfg=2.0, progress=None):
        """Run one prompt. Returns a dict of numpy arrays (SOMA77, 30 fps)."""
        device = self.target_device()
        if device.type != "cpu":
            import comfy.model_management as mm

            mm.free_memory(self.size_bytes() + 1024**3, device)

        def progress_bar(iterable):
            for item in iterable:
                if progress is not None:
                    progress.step()
                yield item

        try:
            self.to(device)
            torch.manual_seed(seed)
            with torch.inference_mode():
                out = self.model(
                    prompts=prompt,
                    num_frames=int(num_frames),
                    num_denoising_steps=int(steps),
                    cfg_weight=[float(text_cfg), 2.0],
                    post_processing=False,
                    return_numpy=False,
                    progress_bar=progress_bar,
                )
                arr = {k: out[k].detach().float().cpu().numpy() for k in
                       ("local_rot_mats", "global_rot_mats", "posed_joints", "root_positions")}
        finally:
            if not self.keep_on_gpu and device.type != "cpu":
                import comfy.model_management as mm

                self.to(torch.device("cpu"))
                mm.soft_empty_cache()

        skel = self.model.output_skeleton
        neutral = skel.neutral_joints.detach().float().cpu().numpy()
        parents = skel.joint_parents.detach().cpu().numpy()
        names = list(skel.bone_order_names)
        return {
            "soma_global_rots": arr["global_rot_mats"].astype("float32"),
            "soma_root_pos": arr["posed_joints"][:, 0].astype("float32"),
            "soma_hip_y": float(-neutral[names.index("LeftToeEnd"), 1]),  # upstream: -neutral_joints[71, 1]
            "local_rot_mats": arr["local_rot_mats"],
            "posed_joints": arr["posed_joints"],
            "neutral_joints": neutral,
            "joint_parents": parents,
            "joint_names": names,
            "fps": 30.0,
            "prompt": prompt,
            "seed": int(seed),
        }
