"""Launch a local Gradio interface for SketchInbetween."""

import argparse
import importlib
import os
import sys
import tempfile
import threading
import uuid
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from sketch.weights import check_assets, verify_pair

FRAME_SIZE = (832, 480)
LAST_FRAME_INDEX = 45

APP_CSS = """
@font-face {
  font-family: 'Sketch DM Sans';
  src: url('https://yinhan-zhang.github.io/sketchinbetween/assets/fonts/dm-sans-400.ttf') format('truetype');
  font-weight: 400;
  font-display: swap;
}
@font-face {
  font-family: 'Sketch DM Sans';
  src: url('https://yinhan-zhang.github.io/sketchinbetween/assets/fonts/dm-sans-600.ttf') format('truetype');
  font-weight: 600;
  font-display: swap;
}
@font-face {
  font-family: 'Sketch Manrope';
  src: url('https://yinhan-zhang.github.io/sketchinbetween/assets/fonts/manrope-700.ttf') format('truetype');
  font-weight: 700;
  font-display: swap;
}

:root {
  --page: #ffffff;
  --panel: #f8f9fb;
  --ink: #19212e;
  --muted: #68717f;
  --pink: #bd3d69;
  --line: #e2e6ec;
  --sage: #eceee9;
}

body, .gradio-container {
  background: var(--page) !important;
  color: var(--ink) !important;
  font-family: 'Sketch DM Sans', 'DM Sans', Arial, sans-serif !important;
}
.gradio-container {
  max-width: 1440px !important;
  padding: 0 5.3% 48px !important;
}
.gradio-container h1, .gradio-container h2, .gradio-container h3 {
  color: var(--ink) !important;
  font-family: 'Sketch Manrope', 'Manrope', Arial, sans-serif !important;
  letter-spacing: -.045em !important;
}
#site-header {
  display: flex;
  align-items: center;
  justify-content: space-between;
  min-height: 72px;
  border-bottom: 1px solid var(--line);
  margin-bottom: 30px;
}
#site-wordmark {
  color: var(--ink);
  font: 700 19px 'Sketch Manrope', 'Manrope', Arial, sans-serif;
  letter-spacing: -.055em;
}
#site-wordmark span { color: var(--pink); }
#site-links { display: flex; gap: 24px; color: var(--muted); font-size: 13px; }
#site-links a:hover { color: var(--pink); }
#hero-copy { padding: 28px 0 34px; }
#hero-eyebrow {
  color: var(--pink);
  font-size: 11px;
  font-weight: 600;
  letter-spacing: .15em;
  text-transform: uppercase;
}
#hero-title {
  margin: 15px 0 12px;
  font: 700 clamp(48px, 7vw, 92px)/1.02 'Sketch Manrope', 'Manrope', Arial, sans-serif;
  letter-spacing: -.075em;
}
#hero-title em { color: var(--pink); font-style: normal; font-weight: 500; }
#hero-subtitle { color: var(--muted); font-size: 16px; line-height: 1.7; }
.section-kicker {
  border-top: 1px solid var(--line);
  margin: 20px 0 18px;
  padding-top: 20px;
  color: var(--muted);
  font-size: 12px;
  font-weight: 600;
  letter-spacing: .13em;
  text-transform: uppercase;
}
#endpoint-inputs, #generation-controls { gap: 22px !important; }
.sketch-upload, #generation-controls > *, .keyframe-card {
  border: 1px solid var(--line) !important;
  border-radius: 7px !important;
  background: var(--panel) !important;
  padding: 12px !important;
}
.sketch-upload img { background: #fff !important; }
#keyframe-area {
  border: 1px solid var(--line) !important;
  border-radius: 8px !important;
  background: #fbfbfa !important;
  padding: 4px 14px 14px !important;
}
#generate-button { margin: 24px 0 8px; }
#generate-button button {
  min-height: 52px !important;
  border: 0 !important;
  border-radius: 100px !important;
  background: var(--pink) !important;
  color: #fff !important;
  font-size: 15px !important;
  font-weight: 600 !important;
  box-shadow: 0 10px 28px #bd3d6926 !important;
  transition: transform .18s ease, box-shadow .18s ease !important;
}
#generate-button button:hover {
  transform: translateY(-2px);
  box-shadow: 0 14px 32px #bd3d6938 !important;
}
input, textarea, select {
  border-color: var(--line) !important;
  border-radius: 5px !important;
}
input:focus, textarea:focus, select:focus {
  border-color: var(--pink) !important;
  box-shadow: 0 0 0 1px var(--pink) !important;
}
#results-area {
  border-top: 1px solid var(--line);
  margin-top: 32px;
  padding-top: 20px;
}
#results-area video, #results-area .gallery {
  border: 1px solid var(--line);
  border-radius: 7px;
  background: var(--panel);
}
#page-footer {
  margin-top: 38px;
  padding: 22px 0 4px;
  border-top: 1px solid var(--line);
  color: var(--muted);
  font-size: 12px;
}
#page-footer a { color: var(--pink); }
@media (max-width: 700px) {
  .gradio-container { padding: 0 18px 32px !important; }
  #site-header { align-items: flex-start; flex-direction: column; gap: 10px; padding: 16px 0; }
  #site-links { flex-wrap: wrap; gap: 12px 18px; }
  #hero-title { font-size: 52px; }
}
"""


def parse_arguments(argv=None):
    """Read model locations and local web-server settings."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=Path("models/Wan-Move-14B-480P"))
    parser.add_argument("--weights", type=Path, default=Path("models/adapter"))
    parser.add_argument("--dino-repo", type=Path, default=Path("models/dinov2"))
    parser.add_argument(
        "--dino-weights",
        type=Path,
        default=Path("models/dinov2_vitb14_pretrain.pth"),
    )
    parser.add_argument("--host", default="127.0.0.1", help="Address for the local web app")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument(
        "--share",
        action="store_true",
        help="Create a public Gradio link (anyone with the link can open the UI)",
    )
    return parser.parse_args(argv)


def load_gradio_package():
    """Import Gradio without letting this file (also named gradio.py) shadow it."""
    script_folder = Path(__file__).resolve().parent
    original_path = sys.path[:]
    try:
        sys.path[:] = [
            entry
            for entry in original_path
            if Path(entry or ".").resolve() != script_folder
        ]
        return importlib.import_module("gradio")
    finally:
        sys.path[:] = original_path


def prepare_drawing(image):
    """Convert an uploaded drawing to the model's RGB canvas size."""
    if image is None:
        raise ValueError("Upload the first and last drawings before generating.")

    # Fit the whole sketch on the model canvas and use white padding if needed.
    image = image.convert("RGB")
    image = ImageOps.pad(image, FRAME_SIZE, method=Image.Resampling.LANCZOS, color="white")
    return np.asarray(image, dtype=np.uint8)


class SketchInbetweenRunner:
    """Load the GPU models once and reuse them for each Generate click."""

    def __init__(self, args):
        self.args = args
        self.pipeline = None
        self.tracker = None
        self.lock = threading.Lock()

    def load_models_if_needed(self):
        if self.pipeline is not None:
            return

        os.environ.update(
            HF_HUB_OFFLINE="1",
            TRANSFORMERS_OFFLINE="1",
            TORCH_FORCE_WEIGHTS_ONLY_LOAD="1",
            SKETCHINBETWEEN_DINO_REPO=str(self.args.dino_repo.resolve()),
            SKETCHINBETWEEN_DINO_WEIGHTS=str(self.args.dino_weights.resolve()),
        )
        check_assets(self.args.base, self.args.dino_repo, self.args.dino_weights)
        verify_pair(self.args.weights)

        from sketch.pipeline import load_models

        self.pipeline, self.tracker = load_models(self.args.base, self.args.weights)

    def generate(
        self,
        first_image,
        last_image,
        keyframe_1_image,
        keyframe_1_index,
        keyframe_2_image,
        keyframe_2_index,
        keyframe_3_image,
        keyframe_3_index,
        prompt,
        seed,
        attention,
    ):
        """Run interpolation and return a video preview, frames, and a short summary."""
        from sketch.pipeline import interpolate
        from infer import save_results

        frame_images = {
            0: prepare_drawing(first_image),
            LAST_FRAME_INDEX: prepare_drawing(last_image),
        }
        keyframe_inputs = (
            (keyframe_1_image, keyframe_1_index),
            (keyframe_2_image, keyframe_2_index),
            (keyframe_3_image, keyframe_3_index),
        )
        for image, frame_index in keyframe_inputs:
            if image is None:
                continue
            if frame_index in frame_images:
                raise ValueError(f"Frame {frame_index} is used more than once.")
            frame_images[frame_index] = prepare_drawing(image)

        if seed is None or not 0 <= int(seed) < 2**32:
            raise ValueError("Seed must be a whole number from 0 through 2^32 - 1.")

        with self.lock:
            self.load_models_if_needed()
            generated_frames = interpolate(
                self.pipeline,
                self.tracker,
                dict(sorted(frame_images.items())),
                prompt or "",
                int(seed),
                attention,
            )

            output_dir = Path(tempfile.gettempdir()) / f"sketchinbetween-{uuid.uuid4().hex}"
            run_info = {
                "frames": len(generated_frames),
                "size": [FRAME_SIZE[0], FRAME_SIZE[1]],
                "input_indices": sorted(frame_images),
                "seed": int(seed),
                "attention": attention,
                "prompt_supplied": bool(prompt),
            }
            save_results(output_dir, generated_frames, run_info)

        frame_gallery = [
            (frame, f"Frame {index:02d}") for index, frame in enumerate(generated_frames)
        ]
        summary = (
            f"Generated {len(generated_frames)} frames at 832 × 480. "
            f"Inputs at frames {', '.join(map(str, sorted(frame_images)))}.\n\n"
            f"Saved preview and PNG frames in: {output_dir}"
        )
        return str(output_dir / "preview.mp4"), frame_gallery, summary


def build_app(gr, runner):
    """Create the page layout and connect the Generate button to the runner."""
    with gr.Blocks(title="SketchInbetween", theme=gr.themes.Soft(), css=APP_CSS) as app:
        gr.HTML(
            """<header id="site-header">
              <a id="site-wordmark" href="https://yinhan-zhang.github.io/sketchinbetween/">Sketch<span>In-between</span></a>
              <nav id="site-links" aria-label="Project links">
                <a href="https://yinhan-zhang.github.io/sketchinbetween/">Project website</a>
                <a href="https://github.com/YinHan-Zhang/sketchinbetween">GitHub</a>
                <a href="https://huggingface.co/SketchInbetween/SketchInbetween/tree/main">Weights</a>
              </nav>
            </header>"""
        )
        gr.HTML(
            """<section id="hero-copy">
              <div id="hero-eyebrow">Generative line-art in-betweening</div>
              <h1 id="hero-title">Two sketches.<br>A world of <em>motion.</em></h1>
              <p id="hero-subtitle">Upload the first and last drawing. Add a few guide frames if you like.<br>
              SketchInbetween will fill the frames between them.</p>
            </section>"""
        )

        gr.HTML('<div class="section-kicker">01 &nbsp; Set the endpoints</div>')
        with gr.Row(elem_id="endpoint-inputs"):
            first_image = gr.Image(
                type="pil", label="First sketch · frame 0", elem_classes=["sketch-upload"]
            )
            last_image = gr.Image(
                type="pil", label="Last sketch · frame 45", elem_classes=["sketch-upload"]
            )

        gr.HTML('<div class="section-kicker">02 &nbsp; Add optional motion guides</div>')
        keyframe_components = []
        with gr.Accordion("Intermediate sketches · up to three", open=False, elem_id="keyframe-area"):
            gr.Markdown(
                "Add a drawing and choose where it belongs in the 46-frame sequence. "
                "Leave a slot blank to skip it."
            )
            with gr.Row():
                for slot_number in range(1, 4):
                    with gr.Column(elem_classes=["keyframe-card"]):
                        keyframe_image = gr.Image(
                            type="pil",
                            label=f"Guide {slot_number}",
                        )
                        keyframe_index = gr.Slider(
                            minimum=1,
                            maximum=44,
                            step=1,
                            value=slot_number * 10,
                            label="Frame index",
                        )
                        keyframe_components.extend((keyframe_image, keyframe_index))

        gr.HTML('<div class="section-kicker">03 &nbsp; Shape the generation</div>')
        with gr.Row(elem_id="generation-controls"):
            prompt = gr.Textbox(
                label="Motion description",
                placeholder="Optional · e.g. the character slowly turns around",
                scale=3,
            )
            with gr.Column(scale=1):
                seed = gr.Number(label="Seed", value=42, precision=0)
                attention = gr.Radio(
                    choices=["dense", "sparse"], value="dense", label="Attention"
                )

        generate_button = gr.Button(
            "Make the in-between", variant="primary", elem_id="generate-button"
        )

        gr.HTML('<div class="section-kicker">04 &nbsp; Explore the result</div>')
        with gr.Column(elem_id="results-area"):
            preview = gr.Video(label="Animation preview")
            gallery = gr.Gallery(
                label="Generated frames",
                columns=6,
                height=420,
                object_fit="contain",
            )
            summary = gr.Textbox(label="Run details", interactive=False, lines=3)

        gr.HTML(
            """<footer id="page-footer">
              Learning Motion Correspondence for Generative Line-Art In-between ·
              <a href="https://yinhan-zhang.github.io/sketchinbetween/">Keep the lines. Find the motion.</a>
            </footer>"""
        )

        generate_button.click(
            fn=runner.generate,
            inputs=[
                first_image,
                last_image,
                *keyframe_components,
                prompt,
                seed,
                attention,
            ],
            outputs=[preview, gallery, summary],
            concurrency_limit=1,
        )
    return app


def main(argv=None):
    args = parse_arguments(argv)
    gr = load_gradio_package()
    runner = SketchInbetweenRunner(args)
    app = build_app(gr, runner)
    app.queue().launch(server_name=args.host, server_port=args.port, share=args.share)


if __name__ == "__main__":
    main()
