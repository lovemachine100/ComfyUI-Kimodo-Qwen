# ComfyUI-Kimodo-Qwen

Text-to-motion inside ComfyUI: NVIDIA Kimodo-SOMA-RP-v1.2 with the Llama-3 text encoder replaced by
`ubaada/kimodo-qwen3-0.6b-adapter`. Needs `peft`, `omegaconf`, `pygltflib` and `opencv-python` (see `requirements.txt`). Derivative of nv-tlabs/kimodo and
ubaada/kimodo-qwen-adapter (see NOTICE).

## Nodes (category `kimodo-qwen`)

| Node | What it does |
|---|---|
| Kimodo (Qwen adapter) Loader | loads the motion model, Qwen3-Embedding-0.6B and the adapter |
| Kimodo Text to Motion | prompt / frames (30 fps) / steps / CFG / seed |
| Kimodo Save Motion | `.npz` (same keys as the adapter's `kimodo_glb.py`) and `.bvh` (SOMA77) |
| Kimodo Retarget to GLB / VRM mesh | bakes the motion into a rigged `.glb` / `.vrm`, writes `.glb` |
| Kimodo Skeleton Preview | stick-figure IMAGE frames + fps, for core Create Video / Save Video |

## Models (`ComfyUI/models/kimodo/`)

| Folder | Source |
|---|---|
| `Kimodo-SOMA-RP-v1.2/` (config.yaml, model.safetensors, stats/, LICENSE) | https://huggingface.co/nvidia/Kimodo-SOMA-RP-v1.2 |
| `Qwen3-Embedding-0.6B/` (model.safetensors, config, tokenizer) | https://huggingface.co/Qwen/Qwen3-Embedding-0.6B |
| `kimodo-qwen3-0.6b-adapter/` (adapter.safetensors, config.json) | https://huggingface.co/ubaada/kimodo-qwen3-0.6b-adapter |

## Limits

- SOMA-RP only (no SMPL-X / G1 models), no kinematic constraints, one prompt per run.
- No foot-skate post-processing (upstream needs the compiled `motion_correction` package).
- Retargeting drives 22 body joints only (no fingers or face), and reads bone names, not the VRM
  humanoid extension. A `.vrm` input is written back as plain `.glb`; VRM metadata is not guaranteed.

## License

Code: Apache-2.0 (LICENSE). Third-party code and skeleton assets: see NOTICE and licenses/.
Model weights are not included and have their own terms (see NOTICE).
