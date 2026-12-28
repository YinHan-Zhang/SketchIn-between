"""Local asset verification and strict loading of inference exports."""

import hashlib
import json
from pathlib import Path

CONDITION = dict(bidir="blend", cend_thr=0.7, cend_keep=0.75, cend_radius=1, tail_full=True)
PREDICTOR = dict(
    grid=(34, 59),
    n_mode=8,
    num_frames=49,
    hid=512,
    scene_dim=768,
    shape_source="chord",
    shape_grid=(16, 28),
    coef_scale=16.0,
    use_scene=True,
    use_conf=True,
    n_field=1,
    z_dim=8,
    z_kmode=4,
)
SG_ROOT = (
    Path(__file__).resolve().parents[1]
    / "traj_predictor/third_party/SuperGluePretrainedNetwork/models"
)


def require_file(path: Path) -> None:
    if not path.is_file() or not path.stat().st_size:
        raise FileNotFoundError(f"Missing or empty asset: {path}")


def sha256(path: Path) -> str:
    require_file(path)
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024**2), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_pair(folder: Path) -> dict[str, str]:
    """Verify the adapter and predictor checksums before loading."""
    receipt = json.loads((folder / "receipt.json").read_text(encoding="utf-8"))
    hashes = {name: sha256(folder / f"{name}.pt") for name in ("lora", "traj")}
    if receipt != hashes:
        raise ValueError("Adapter pair does not match receipt.json")
    return hashes


def check_assets(base: Path, repo: Path, dino: Path) -> None:
    for name in (
        "config.json",
        "models_t5_umt5-xxl-enc-bf16.pth",
        "models_clip_open-clip-xlm-roberta-large-vit-huge-14.pth",
        "Wan2.1_VAE.pth",
        "google/umt5-xxl/tokenizer_config.json",
        "xlm-roberta-large/tokenizer_config.json",
    ):
        require_file(base / name)
    index = base / "diffusion_pytorch_model.safetensors.index.json"
    shards = json.loads(index.read_text(encoding="utf-8")).get("weight_map")
    if not isinstance(shards, dict) or not shards:
        raise ValueError("Empty or invalid diffusion shard index")
    for name in set(shards.values()):
        if Path(name).name != name or not name.endswith(".safetensors"):
            raise ValueError("Expected local safetensors shard filenames")
        require_file(base / name)
    require_file(repo / "hubconf.py")
    for module in ("matching", "superglue", "superpoint"):
        require_file(SG_ROOT / f"{module}.py")
    pins = {
        dino: "0b8b82f85de91b424aded121c7e1dcc2b7bc6d0adeea651bf73a13307fad8c73",
        SG_ROOT
        / "weights/superglue_indoor.pth": "0e710469be25ebe1e2ccf68edcae8b2945b0617c8e7e68412251d9d47f5052b1",
        SG_ROOT
        / "weights/superpoint_v1.pth": "52b6708629640ca883673b5d5c097c4ddad37d8048b33f09c8ca0d69db12c40e",
    }
    for path, expected in pins.items():
        if sha256(path) != expected:
            raise ValueError(f"Unexpected feature weight digest: {path.name}")


def load_predictor(path: Path):
    import torch

    from traj_predictor.models.predictor import TrajPredictor

    data = torch.load(path, map_location="cpu", weights_only=True)
    if data["build"] != PREDICTOR:
        raise ValueError("Unsupported trajectory architecture")
    predictor = TrajPredictor(**PREDICTOR)
    predictor.load_state_dict(data["model"], strict=True)
    prior = data["z_prior"]
    predictor.set_z_prior(prior["mean"], prior["cov"])
    return predictor.eval().requires_grad_(False)


def attach_adapter(model, path: Path):
    import torch

    from wan.lora import (
        LoRAConfig,
        inject_lora_into_model,
        load_lora_weights,
        merge_lora_weights,
    )

    data = torch.load(path, map_location="cpu", weights_only=True)
    config = LoRAConfig(rank=128, alpha=128, dropout=0.0)
    if data["lora_config"] != dict(rank=128, alpha=128, target_modules=config.target_modules):
        raise ValueError("Unsupported LoRA configuration")
    if data["interp_cond"] != dict(CONDITION, y_version="tail_clean_v2"):
        raise ValueError("Incompatible interpolation conditioning")
    state = data["lora_state"]
    model, modules = inject_lora_into_model(model, config)
    expected = {
        f"{name}.lora_{side}.weight": getattr(layer, f"lora_{side}").weight.shape
        for name, layer in modules.items()
        for side in "AB"
    }
    if not expected or set(state) != set(expected):
        raise ValueError("LoRA keys do not match the base model")
    for key, shape in expected.items():
        if state[key].shape != shape or not state[key].is_floating_point():
            raise ValueError(f"Invalid adapter tensor: {key}")
    load_lora_weights(modules, state, strict=True)
    return merge_lora_weights(model, modules).eval().requires_grad_(False)
