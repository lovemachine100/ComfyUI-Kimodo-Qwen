"""ComfyUI nodes. Heavy imports stay inside the functions."""

import os
import tempfile
from pathlib import Path

import folder_paths

FOLDER_KEY = "kimodo"
folder_paths.add_model_folder_path(FOLDER_KEY, os.path.join(folder_paths.models_dir, "kimodo"))

MOTION = "KIMODO_QWEN_MOTION"
MODEL = "KIMODO_QWEN_MODEL"
CATEGORY = "kimodo-qwen"


def _model_dirs(required_file, prefer):
    """Sub-folders of every `kimodo` model path that contain `required_file`; names containing `prefer` first."""
    found = {}
    for base in folder_paths.get_folder_paths(FOLDER_KEY):
        if not os.path.isdir(base):
            continue
        for name in sorted(os.listdir(base)):
            if os.path.isfile(os.path.join(base, name, required_file)):
                found.setdefault(name, os.path.join(base, name))
    names = sorted(found, key=lambda n: (prefer.lower() not in n.lower(), n))
    return names, found


def _resolve(name, required_file):
    _, found = _model_dirs(required_file, "")
    if name not in found:
        raise RuntimeError(f"[KimodoQwen] model folder '{name}' (with {required_file}) not found under models/kimodo/")
    return found[name]


class KimodoQwenLoader:
    _cache = {}

    @classmethod
    def INPUT_TYPES(cls):
        def combo(required_file, prefer):
            names, _ = _model_dirs(required_file, prefer)
            return (names or ["(none found in models/kimodo)"],)

        return {
            "required": {
                "kimodo_model": combo("config.yaml", "Kimodo-SOMA"),
                "text_encoder": combo("tokenizer.json", "Qwen3-Embedding"),
                "adapter": combo("adapter.safetensors", "adapter"),
                "precision": (["bf16", "fp32"], {"default": "bf16"}),
                "device": (["auto", "cpu"], {"default": "auto"}),
                "keep_on_gpu": ("BOOLEAN", {"default": False, "tooltip": "Keep the models in VRAM between runs."}),
            }
        }

    RETURN_TYPES = (MODEL,)
    RETURN_NAMES = ("model",)
    FUNCTION = "load"
    CATEGORY = CATEGORY

    def load(self, kimodo_model, text_encoder, adapter, precision, device, keep_on_gpu):
        from .runtime import KimodoQwenBundle

        dirs = (
            _resolve(kimodo_model, "config.yaml"),
            _resolve(text_encoder, "tokenizer.json"),
            _resolve(adapter, "adapter.safetensors"),
        )
        key = (*dirs, precision, device)
        bundle = self._cache.get(key)
        if bundle is None:
            self._cache.clear()
            bundle = KimodoQwenBundle(*dirs, precision=precision, device=device)
            self._cache[key] = bundle
        if bundle.keep_on_gpu and not keep_on_gpu:
            import torch

            bundle.to(torch.device("cpu"))
        bundle.keep_on_gpu = keep_on_gpu
        return (bundle,)


class KimodoQwenGenerate:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": (MODEL,),
                "prompt": ("STRING", {"multiline": True, "default": "A person waves hello."}),
                "num_frames": ("INT", {"default": 150, "min": 15, "max": 600,
                                       "tooltip": "30 fps. Kimodo is meant for clips up to 10 s (300 frames)."}),
                "steps": ("INT", {"default": 50, "min": 1, "max": 1000}),
                "text_cfg": ("FLOAT", {"default": 2.0, "min": 0.0, "max": 10.0, "step": 0.1}),
                "seed": ("INT", {"default": 42, "min": 0, "max": 0xFFFFFFFFFFFF, "control_after_generate": True}),
            }
        }

    RETURN_TYPES = (MOTION, "STRING")
    RETURN_NAMES = ("motion", "info")
    FUNCTION = "generate"
    CATEGORY = CATEGORY

    def generate(self, model, prompt, num_frames, steps, text_cfg, seed):
        import time

        import comfy.model_management as mm
        import comfy.utils

        if not prompt.strip():
            raise RuntimeError("[KimodoQwenGenerate] prompt is empty.")
        pbar = comfy.utils.ProgressBar(steps)

        class Progress:
            def step(self):
                mm.throw_exception_if_processing_interrupted()
                pbar.update(1)

        t = time.perf_counter()
        motion = model.generate(prompt, num_frames, steps, seed, text_cfg, progress=Progress())
        info = (f"{num_frames} frames @ 30 fps, {steps} steps, seed {seed}, {model.precision}, "
                f"{time.perf_counter() - t:.2f} s")
        print(f"[KimodoQwen] {info}")
        return (motion, info)


class KimodoQwenSaveMotion:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "motion": (MOTION,),
                "filename_prefix": ("STRING", {"default": "kimodo/motion"}),
                "save_npz": ("BOOLEAN", {"default": True}),
                "save_bvh": ("BOOLEAN", {"default": True}),
                "bvh_scale": ("FLOAT", {"default": 100.0, "min": 0.001, "max": 1000.0, "step": 0.001,
                                        "tooltip": "100 = centimeters."}),
            }
        }

    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("npz_path", "bvh_path")
    FUNCTION = "save"
    OUTPUT_NODE = True
    CATEGORY = CATEGORY

    def save(self, motion, filename_prefix, save_npz, save_bvh, bvh_scale):
        from . import exporters

        folder, name, counter, _, _ = folder_paths.get_save_image_path(
            filename_prefix, folder_paths.get_output_directory()
        )
        stem = os.path.join(folder, f"{name}_{counter:05}_")
        npz_path, bvh_path = "", ""
        if save_npz:
            npz_path = stem + ".npz"
            exporters.save_npz(npz_path, motion)
        if save_bvh:
            bvh_path = stem + ".bvh"
            exporters.save_bvh(bvh_path, motion, scale=bvh_scale)
        text = "\n".join(p for p in (npz_path, bvh_path) if p) or "(nothing saved)"
        return {"ui": {"text": [text]}, "result": (npz_path, bvh_path)}


class KimodoQwenRetargetGLB:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "motion": (MOTION,),
                "character_path": ("STRING", {"default": "character.glb",
                                              "tooltip": "Rigged .glb / .vrm. Absolute, or relative to input/."}),
                "filename_prefix": ("STRING", {"default": "kimodo/retarget"}),
                "anims_only": ("BOOLEAN", {"default": False, "tooltip": "Strip meshes and textures."}),
            },
            "optional": {
                "bone_map_path": ("STRING", {"default": "",
                                             "tooltip": "Optional JSON: target bone name -> SOMA bone name."}),
            },
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("glb_path",)
    FUNCTION = "bake"
    OUTPUT_NODE = True
    CATEGORY = CATEGORY

    @staticmethod
    def _input_path(path):
        path = path.strip().strip('"')
        p = Path(path)
        return p if p.is_absolute() else Path(folder_paths.get_input_directory()) / p

    def bake(self, motion, character_path, filename_prefix, anims_only, bone_map_path=""):
        from . import exporters
        from .adapter_vendor.retarget_glb import bake_clips_into_glb

        src = self._input_path(character_path)
        if not src.is_file():
            raise RuntimeError(f"[KimodoQwenRetargetGLB] character file not found: {src}")
        bone_map = self._input_path(bone_map_path) if bone_map_path.strip() else None
        folder, name, counter, _, _ = folder_paths.get_save_image_path(
            filename_prefix, folder_paths.get_output_directory()
        )
        out = Path(folder) / f"{name}_{counter:05}_.glb"
        with tempfile.TemporaryDirectory() as tmp:
            clip = Path(tmp) / f"{name}_{counter:05}.npz"  # file stem becomes the glTF animation name
            exporters.save_npz(clip, motion)
            bake_clips_into_glb(src, [clip], out, bone_map, anims_only)
        return {"ui": {"text": [str(out)]}, "result": (str(out),)}


class KimodoQwenPreview:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "motion": (MOTION,),
                "width": ("INT", {"default": 640, "min": 128, "max": 2048, "step": 16}),
                "height": ("INT", {"default": 640, "min": 128, "max": 2048, "step": 16}),
                "view": (["three_quarter", "front", "side", "back"], {"default": "three_quarter"}),
                "follow_root": ("BOOLEAN", {"default": True}),
                "show_fingers": ("BOOLEAN", {"default": False}),
                "show_prompt": ("BOOLEAN", {"default": True}),
            }
        }

    RETURN_TYPES = ("IMAGE", "FLOAT")
    RETURN_NAMES = ("images", "fps")
    FUNCTION = "render"
    CATEGORY = CATEGORY

    def render(self, motion, width, height, view, follow_root, show_fingers, show_prompt):
        import comfy.utils
        import torch

        from .exporters import render_preview

        pbar = comfy.utils.ProgressBar(len(motion["posed_joints"]))

        class Progress:
            def step(self):
                pbar.update(1)

        frames = render_preview(motion, width, height, view, follow_root, show_fingers, show_prompt,
                                progress=Progress())
        return (torch.from_numpy(frames).float().div_(255.0), float(motion["fps"]))


NODE_CLASS_MAPPINGS = {
    "KimodoQwenLoader": KimodoQwenLoader,
    "KimodoQwenGenerate": KimodoQwenGenerate,
    "KimodoQwenSaveMotion": KimodoQwenSaveMotion,
    "KimodoQwenRetargetGLB": KimodoQwenRetargetGLB,
    "KimodoQwenPreview": KimodoQwenPreview,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "KimodoQwenLoader": "Kimodo (Qwen adapter) Loader",
    "KimodoQwenGenerate": "Kimodo Text to Motion",
    "KimodoQwenSaveMotion": "Kimodo Save Motion (NPZ / BVH)",
    "KimodoQwenRetargetGLB": "Kimodo Retarget to GLB / VRM mesh",
    "KimodoQwenPreview": "Kimodo Skeleton Preview",
}
