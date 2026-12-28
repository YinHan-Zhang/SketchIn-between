# SketchInbetween

Linux · Python 3.10 · CUDA 12.8 · one BF16-capable NVIDIA GPU

```bash
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python -m pip install flash-attn==2.8.3 --no-build-isolation
```

| Path | Required files |
|---|---|
| `models/Wan-Move-14B-480P/` | Wan-Move base model and tokenizers |
| `models/adapter/` | `lora.pt`, `traj.pt`, `receipt.json` |
| `models/dinov2/` | Trusted [DINOv2 source](https://github.com/facebookresearch/dinov2/tree/7764ea0f912e53c92e82eb78a2a1631e92725fc8) |
| `models/dinov2_vitb14_pretrain.pth` | ViT-B/14 weights |
| `traj_predictor/third_party/SuperGluePretrainedNetwork/` | [SuperGlue source](https://github.com/magicleap/SuperGluePretrainedNetwork/tree/ddcf11f42e7e0732a0c4607648f9448ea8d73590) with indoor and SuperPoint weights |

Use opaque 832 × 480 RGB or grayscale PNG or JPEG images and a new output directory.

```bash
python infer.py --base models/Wan-Move-14B-480P --weights models/adapter \
  --dino-repo models/dinov2 --dino-weights models/dinov2_vitb14_pretrain.pth \
  --first first.png --last last.png --output result
```

Add `--keyframe 22=middle.png` to guide an intermediate frame (repeatable at indices 1–44), `--attention sparse` to use sparse attention, or `--check` to validate local files.

Output includes 46 PNG frames, `preview.mp4` and `run.json`. Frames 0 and 45 use the supplied endpoints.
