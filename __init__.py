"""ComfyUI-Kimodo-Qwen: text-to-motion with NVIDIA Kimodo-SOMA-RP and the Qwen3-0.6B text encoder adapter.

Derived from nv-tlabs/kimodo and ubaada/kimodo-qwen-adapter (both Apache-2.0); see NOTICE.
"""
from .nodes import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
