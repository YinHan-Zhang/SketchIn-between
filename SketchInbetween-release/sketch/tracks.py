# Adapted for standalone SketchInbetween inference. See NOTICE.
"""Predict motion from the two endpoints."""

import numpy as np
import torch


class Tracker:
    def __init__(self, model, device):
        from traj_predictor.data.region_match import RegionMatcher
        from traj_predictor.data.regions import PatchFeatureExtractor

        self.model = model
        self.dev = device
        self.extractor = PatchFeatureExtractor(device=str(device), target_grid=(34, 59))
        self.matcher = RegionMatcher(device=str(device), alpha=0.5, extractor=self.extractor)

    def __call__(self, first, last):
        from traj_predictor.data.features import build_online_inputs

        features = build_online_inputs(first, last, self.extractor, self.matcher, num_points=157)
        return self.predict(features, 0.5)

    def predict(self, arrays: dict, c_match_thr: float = 0.5):
        """Return pixel tracks [T,N,2] and Boolean visibility [T,N]."""
        dev = self.dev

        def g(k, dtype=None):
            x = torch.as_tensor(
                np.ascontiguousarray(arrays[k]) if isinstance(arrays[k], np.ndarray) else arrays[k]
            )
            return x.to(dev).unsqueeze(0) if dtype is None else x.to(dev, dtype).unsqueeze(0)

        n = int(np.asarray(arrays["p0"]).shape[0])
        valid = arrays.get("valid", np.ones(n, dtype=bool))
        with torch.no_grad():
            z = None
            if getattr(self.model, "z_dim", 0) > 0:
                z = self.model.deploy_z(1).to(g("p0").dtype)
            o = self.model(
                g("corr"),
                g("cand", torch.bool),
                g("score_map"),
                g("patch0"),
                g("p0"),
                prior=g("motion_prior"),
                valid=torch.as_tensor(
                    np.ascontiguousarray(valid), dtype=torch.bool, device=dev
                ).unsqueeze(0),
                ep=None,
                scene=torch.as_tensor(np.ascontiguousarray(arrays["scene"]), device=dev).unsqueeze(
                    0
                ),
                field=g("sg_prior"),
                z=z,
            )
        tracks = o.tracks[0].detach().cpu().numpy().astype(np.float32)
        vis = o.visibility[0].detach().cpu().numpy() > 0.5
        if c_match_thr > 0:
            vis = vis & (o.c_match[0].detach().cpu().numpy() > c_match_thr)[None, :]

        valid = np.asarray(arrays.get("valid")) if arrays.get("valid") is not None else None
        if valid is not None and not bool(np.all(valid)):
            vis = vis & valid[None, :]
        return tracks, vis
