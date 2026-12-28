# SketchInbetween

<p align="center">
  <strong>Learning Motion Correspondence for Generative Line-Art In-between</strong><br>
  Two sketches. A world of motion.
</p>

<p align="center">
  <a href="#demo">Demo</a> ·
  <a href="#framework">Framework</a> ·
  <a href="https://yinhan-zhang.github.io/sketchinbetween/">Project website</a> ·
  <a href="https://huggingface.co/SketchInbetween/SketchInbetween/tree/main">Model weights</a> ·
  <a href="https://github.com/YinHan-Zhang/sketchinbetween">GitHub</a>
</p>

<p align="center">
  <a href="https://yinhan-zhang.github.io/sketchinbetween/">
    <img src="https://yinhan-zhang.github.io/sketchinbetween/assets/show/case18/poster.webp" alt="SketchInbetween line-art interpolation preview" width="760">
  </a>
</p>

## Demo

<p align="center">
  <strong>Project demo · 4 minutes</strong>
</p>

https://github.com/user-attachments/assets/1e6dc66b-d976-42f7-9fcc-8baa42f3fdfc

<p align="center"><a href="assets/demo_video_github.mp4">Download the compressed H.264 video · 9.7 MB</a></p>

## Framework

<p align="center">
  <a href="assets/framework.pdf">
    <img src="assets/framework_preview.png" alt="SketchInbetween joint bidirectional training framework, trajectory predictor, feature transport, and sparse motion attention" width="100%">
  </a>
</p>

<p align="center"><a href="assets/framework.pdf">View the full-resolution framework PDF</a></p>

SketchInbetween generates a line-art sequence from a first and a last drawing. It predicts motion correspondences between the endpoints, transports endpoint features along the predicted trajectories, and uses trajectory-guided attention to generate the in-between frames.

## What’s included

- **Endpoint-guided interpolation:** generate a 46-frame sequence from two 832 × 480 sketches.
- **Intermediate guidance:** provide optional keyframes at indices 1–44.
- **Dense or sparse attention:** choose the generation path with `--attention`.
- **Reproducible outputs:** save individual frames, an MP4 preview, and run metadata.

## Requirements

- Linux
- Python 3.10
- CUDA 12.8
- One BF16-capable NVIDIA GPU

Install PyTorch and the project dependencies in a fresh environment:

```bash
python -m pip install torch==2.8.0 torchvision==0.23.0 \
  --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python -m pip install flash-attn==2.8.3 --no-build-isolation
```

## Interactive app

Launch a local Gradio page after the model assets are in place:

```bash
python gradio.py
```

By default, the app uses the asset paths listed below and opens at `http://127.0.0.1:7860`. If your files are elsewhere, pass `--base`, `--weights`, `--dino-repo`, and `--dino-weights`. Upload the first and last sketches, then optionally add up to three intermediate observations. The app fits uploaded images onto the 832 × 480 canvas and shows both an MP4 preview and the generated frames.

## Model assets

Download `lora.pt`, `traj.pt`, and `receipt.json` from the [SketchInbetween Hugging Face repository](https://huggingface.co/SketchInbetween/SketchInbetween/tree/main) into `models/adapter/`. The repository contains the paired adapter and trajectory predictor; the base model and feature-extractor assets must be available locally as well.

| Local path | Contents |
| --- | --- |
| `models/Wan-Move-14B-480P/` | Base model, tokenizer files, and VAE required by inference |
| `models/adapter/` | `lora.pt`, `traj.pt`, and `receipt.json` from the Hugging Face repository |
| `models/dinov2/` | DINOv2 source checkout at [the pinned revision](https://github.com/facebookresearch/dinov2/tree/7764ea0f912e53c92e82eb78a2a1631e92725fc8) |
| `models/dinov2_vitb14_pretrain.pth` | DINOv2 ViT-B/14 pretrained weights |
| `traj_predictor/third_party/SuperGluePretrainedNetwork/` | SuperGlue source at [the pinned revision](https://github.com/magicleap/SuperGluePretrainedNetwork/tree/ddcf11f42e7e0732a0c4607648f9448ea8d73590), including indoor and SuperPoint weights |

Run the asset and input checks before inference:

```bash
python infer.py --check \
  --base models/Wan-Move-14B-480P \
  --weights models/adapter \
  --dino-repo models/dinov2 \
  --dino-weights models/dinov2_vitb14_pretrain.pth \
  --first first.png \
  --last last.png
```

## Run inference

Provide opaque RGB or grayscale PNG/JPEG sketches at 832 × 480. The first and last images become frames 0 and 45. Choose a new output directory for each run:

```bash
python infer.py \
  --base models/Wan-Move-14B-480P \
  --weights models/adapter \
  --dino-repo models/dinov2 \
  --dino-weights models/dinov2_vitb14_pretrain.pth \
  --first first.png \
  --last last.png \
  --output result
```

Add one or more intermediate observations with `--keyframe INDEX=PATH`. For example, `--keyframe 22=middle.png` uses `middle.png` at frame 22. Use `--attention sparse` to enable sparse attention, `--prompt "..."` to provide an optional motion description, or `--seed 123` to choose a different seed.

Each run writes 46 PNGs to `result/frames/`, a 12 FPS `result/preview.mp4`, and a `result/run.json` record. Frames 0 and 45 are restored from the supplied endpoint images.

## Citation

For the project overview, interactive results, method, and experiments, visit the [project website](https://yinhan-zhang.github.io/sketchinbetween/).
