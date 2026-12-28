"""Generate the in-between drawings for a pair of endpoint sketches."""

import argparse
import json
import os
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from sketch.weights import check_assets, verify_pair

FRAME_WIDTH = 832
FRAME_HEIGHT = 480
FIRST_FRAME_INDEX = 0
LAST_FRAME_INDEX = 45
PREVIEW_FPS = 12


def parse_arguments(argv=None):
    """Read command-line options and check values that do not need file access."""
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    required_paths = (
        ("base", "Local SketchInbetween base model directory"),
        ("weights", "Directory with the paired adapter, predictor and receipt"),
        ("dino-repo", "Trusted local DINOv2 source checkout"),
        ("dino-weights", "Local ViT-B/14 weights"),
        ("first", "First drawing at index 0"),
        ("last", "Last drawing at index 45"),
    )
    for option, description in required_paths:
        parser.add_argument(f"--{option}", type=Path, required=True, help=description)

    parser.add_argument(
        "--keyframe",
        action="append",
        default=[],
        metavar="INDEX=PATH",
        help="Extra drawing at index 1 through 44. You can repeat this option.",
    )
    parser.add_argument("--prompt", default="", help="Optional motion description")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (0 to 2^32 - 1)")
    parser.add_argument("--attention", choices=("dense", "sparse"), default="dense")
    parser.add_argument(
        "--output", type=Path, help="New directory for frames, preview and metadata"
    )
    parser.add_argument(
        "--check", action="store_true", help="Check input files and model assets, then exit"
    )

    args = parser.parse_args(argv)
    if not args.check and args.output is None:
        parser.error("--output is required unless you use --check")
    if not 0 <= args.seed < 2**32:
        parser.error("--seed must be between 0 and 2^32 - 1")
    return args


def collect_frame_paths(first_path, last_path, keyframe_options):
    """Map each requested frame index to the image file for that frame."""
    frame_paths = {
        FIRST_FRAME_INDEX: first_path,
        LAST_FRAME_INDEX: last_path,
    }

    for option in keyframe_options:
        index_text, separator, path_text = option.partition("=")
        valid_index = (
            separator == "="
            and index_text.isascii()
            and index_text.isdecimal()
            and 1 <= int(index_text) <= 44
        )
        if not valid_index or not path_text:
            raise ValueError("Use --keyframe INDEX=PATH with an index from 1 through 44")

        frame_index = int(index_text)
        if frame_index in frame_paths:
            raise ValueError(f"Frame index {frame_index} was provided more than once")
        frame_paths[frame_index] = Path(path_text)

    return dict(sorted(frame_paths.items()))


def read_drawing(path):
    """Load one opaque 832 × 480 PNG or JPEG as an RGB array."""
    import numpy as np
    from PIL import Image

    with Image.open(path, formats=("PNG", "JPEG")) as image:
        expected_size = (FRAME_WIDTH, FRAME_HEIGHT)
        if image.size != expected_size or getattr(image, "is_animated", False):
            raise ValueError(
                f"Expected one {FRAME_WIDTH} x {FRAME_HEIGHT} image: {path.name}"
            )
        if image.mode not in ("L", "RGB") or "transparency" in image.info:
            raise ValueError(f"Use an opaque RGB or grayscale drawing: {path.name}")
        return np.array(image.convert("RGB"), dtype=np.uint8)


def save_results(output_dir, frames, metadata):
    """Save numbered PNG frames, an MP4 preview, and run metadata."""
    import imageio_ffmpeg
    from PIL import Image

    output_dir.mkdir(parents=True, exist_ok=False)

    try:
        # Build everything in a temporary folder so incomplete outputs are not exposed.
        with TemporaryDirectory(dir=output_dir, prefix=".work-") as temporary_dir:
            staging_dir = Path(temporary_dir)
            frames_dir = staging_dir / "frames"
            frames_dir.mkdir()

            for frame_index, frame in enumerate(frames):
                frame_path = frames_dir / f"{frame_index:03d}.png"
                Image.fromarray(frame).save(frame_path)

            ffmpeg_command = [
                imageio_ffmpeg.get_ffmpeg_exe(),
                "-nostdin",
                "-v",
                "error",
                "-n",
                "-framerate",
                str(PREVIEW_FPS),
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
            ]
            subprocess.run(ffmpeg_command, cwd=staging_dir, check=True)

            metadata_path = staging_dir / "run.json"
            metadata_path.write_text(
                json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
            )

            # Move complete outputs into place only after all three are ready.
            for name in ("frames", "preview.mp4", "run.json"):
                (staging_dir / name).rename(output_dir / name)
    except BaseException:
        if not any(output_dir.iterdir()):
            output_dir.rmdir()
        raise


def set_offline_model_environment(args):
    """Point model loading at local files and prevent network downloads."""
    os.environ.update(
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        TORCH_FORCE_WEIGHTS_ONLY_LOAD="1",
        SKETCHINBETWEEN_DINO_REPO=str(args.dino_repo.resolve()),
        SKETCHINBETWEEN_DINO_WEIGHTS=str(args.dino_weights.resolve()),
    )


def main(argv=None):
    args = parse_arguments(argv)
    set_offline_model_environment(args)

    if not args.check and os.path.lexists(args.output):
        raise FileExistsError("Choose a new output directory")

    frame_paths = collect_frame_paths(args.first, args.last, args.keyframe)
    input_frames = {
        frame_index: read_drawing(path)
        for frame_index, path in frame_paths.items()
    }

    # Validate all local assets before loading the large models onto the GPU.
    check_assets(args.base, args.dino_repo, args.dino_weights)
    weight_hashes = verify_pair(args.weights)
    if args.check:
        print("Inputs, asset layout and adapter checksums passed.")
        return

    from sketch.pipeline import GUIDANCE, SHIFT, STEPS, interpolate, load_models

    pipeline, tracker = load_models(args.base, args.weights)
    generated_frames = interpolate(
        pipeline,
        tracker,
        input_frames,
        args.prompt,
        args.seed,
        args.attention,
    )

    run_metadata = {
        "frames": len(generated_frames),
        "size": [FRAME_WIDTH, FRAME_HEIGHT],
        "preview_fps": PREVIEW_FPS,
        "input_indices": list(frame_paths),
        "restored_endpoints": [FIRST_FRAME_INDEX, LAST_FRAME_INDEX],
        "seed": args.seed,
        "attention": args.attention,
        "prompt_supplied": bool(args.prompt),
        "sampler": "unipc",
        "steps": STEPS,
        "shift": SHIFT,
        "guidance": GUIDANCE,
        "weights_sha256": weight_hashes,
    }
    save_results(args.output, generated_frames, run_metadata)
    print(
        f"Wrote {len(generated_frames)} frames, preview.mp4 and run.json "
        f"to {args.output}"
    )


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, subprocess.CalledProcessError) as error:
        raise SystemExit(f"Inference stopped: {error}") from error
