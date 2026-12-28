"""Interpolate a single pair of drawings on a fixed 46-frame timeline."""

import argparse
import json
import os
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from sketch.weights import check_assets, verify_pair


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for name, help_text in (
        ("base", "Local Wan-Move-14B-480P directory"),
        ("weights", "Directory with the paired adapter, predictor and receipt"),
        ("dino-repo", "Trusted local DINOv2 source checkout"),
        ("dino-weights", "Local ViT-B/14 weights"),
        ("first", "First drawing at index 0"),
        ("last", "Last drawing at index 45"),
    ):
        parser.add_argument("--" + name, type=Path, required=True, help=help_text)
    parser.add_argument(
        "--keyframe",
        action="append",
        default=[],
        metavar="INDEX=PATH",
        help="Additional observation at index 1 through 44. Repeat as needed.",
    )
    parser.add_argument("--prompt", default="", help="Optional motion description")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--attention", choices=("dense", "sparse"), default="dense")
    parser.add_argument(
        "--output", type=Path, help="New directory for frames, preview and metadata"
    )
    parser.add_argument(
        "--check", action="store_true", help="Check inputs and assets without inference"
    )
    args = parser.parse_args(argv)
    if not args.check and args.output is None:
        parser.error("--output is required for inference")
    if not 0 <= args.seed < 2**32:
        parser.error("--seed must be an unsigned 32-bit integer")
    return args


def key_paths(first, last, entries):
    paths = {0: first, 45: last}
    for entry in entries:
        key, _, filename = entry.partition("=")
        if not filename or not key.isascii() or not key.isdecimal() or not 1 <= int(key) <= 44:
            raise ValueError("Use --keyframe INDEX=PATH with indices from 1 through 44")
        if int(key) in paths:
            raise ValueError(f"Duplicate keyframe index {key}")
        paths[int(key)] = Path(filename)
    return dict(sorted(paths.items()))


def read_frame(path):
    import numpy as np
    from PIL import Image

    with Image.open(path, formats=("PNG", "JPEG")) as image:
        if image.size != (832, 480) or getattr(image, "is_animated", False):
            raise ValueError(f"Expected a single 832 x 480 image: {path.name}")
        if image.mode not in ("L", "RGB") or "transparency" in image.info:
            raise ValueError(f"Use opaque 8-bit RGB or grayscale drawings: {path.name}")
        return np.array(image.convert("RGB"), dtype=np.uint8)


def save_result(output, frames, metadata):
    """Write frames and preview before the completion record."""
    import imageio_ffmpeg
    from PIL import Image

    output.mkdir(parents=True, exist_ok=False)
    try:
        with TemporaryDirectory(dir=output, prefix=".work-") as work:
            root = Path(work)
            (root / "frames").mkdir()
            for i, frame in enumerate(frames):
                Image.fromarray(frame).save(root / "frames" / f"{i:03d}.png")
            subprocess.run(
                [
                    imageio_ffmpeg.get_ffmpeg_exe(),
                    "-nostdin",
                    "-v",
                    "error",
                    "-n",
                    "-framerate",
                    "12",
                    "-i",
                    "frames/%03d.png",
                    "-c:v",
                    "libx264",
                    "-crf",
                    "16",
                    "-pix_fmt",
                    "yuv420p",
                    "-movflags",
                    "+faststart",
                    "preview.mp4",
                ],
                cwd=root,
                check=True,
            )
            (root / "run.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
            for name in ("frames", "preview.mp4", "run.json"):
                (root / name).rename(output / name)
    except BaseException:
        if not any(output.iterdir()):
            output.rmdir()
        raise


def main(argv=None):
    args = parse_args(argv)
    os.environ.update(
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        TORCH_FORCE_WEIGHTS_ONLY_LOAD="1",
        SKETCHINBETWEEN_DINO_REPO=str(args.dino_repo.resolve()),
        SKETCHINBETWEEN_DINO_WEIGHTS=str(args.dino_weights.resolve()),
    )
    if not args.check and os.path.lexists(args.output):
        raise FileExistsError("Choose a new output directory")
    paths = key_paths(args.first, args.last, args.keyframe)
    images = {i: read_frame(path) for i, path in paths.items()}
    check_assets(args.base, args.dino_repo, args.dino_weights)
    hashes = verify_pair(args.weights)
    if args.check:
        print("Inputs, asset layout and adapter checksums passed.")
        return
    from sketch.pipeline import GUIDANCE, SHIFT, STEPS, interpolate, load_models

    pipe, tracker = load_models(args.base, args.weights)
    frames = interpolate(pipe, tracker, images, args.prompt, args.seed, args.attention)
    save_result(
        args.output,
        frames,
        {
            "frames": len(frames),
            "size": [832, 480],
            "preview_fps": 12,
            "input_indices": list(paths),
            "restored_endpoints": [0, 45],
            "seed": args.seed,
            "attention": args.attention,
            "prompt_supplied": bool(args.prompt),
            "sampler": "unipc",
            "steps": STEPS,
            "shift": SHIFT,
            "guidance": GUIDANCE,
            "weights_sha256": hashes,
        },
    )
    print(f"Wrote {len(frames)} frames, preview.mp4 and run.json to {args.output}")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, subprocess.CalledProcessError) as exc:
        raise SystemExit(f"Inference stopped: {exc}") from exc
