# Vendored from https://github.com/nv-tlabs/kimodo @ e1c219c99b4b94ba48be1fb6a1cbc64ecee4c954 (Apache-2.0).
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Modified for ComfyUI-Kimodo-Qwen: only load_checkpoint_state_dict is kept (no hydra/registry).
from pathlib import Path
from typing import Union

from safetensors.torch import load_file


def load_checkpoint_state_dict(ckpt_path: Union[str, Path]) -> dict:
    """Load a .safetensors checkpoint (the pickle branch of upstream is removed)."""
    ckpt_path = str(ckpt_path)
    if not ckpt_path.endswith(".safetensors"):
        raise ValueError(f"Unsupported checkpoint format: {ckpt_path}")
    return {k: v.detach().cpu() for k, v in load_file(ckpt_path).items()}
