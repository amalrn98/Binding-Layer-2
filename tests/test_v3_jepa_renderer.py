"""Tests for deterministic MuJoCo 3D / PyMunk 2D video rollout rendering and JEPA helpers."""

from __future__ import annotations

import numpy as np

from binding_layer.experiments.v3_cartesian import build_multidomain_e1_benchmark
from binding_layer.plugins.jepa_world_model import latent_divergence, render_scene_video_frames


def test_pymunk_and_mujoco_video_renderers_produce_motion() -> None:
    samples = build_multidomain_e1_benchmark()
    pm = next(s.ground_truth_scene for s in samples if s.sample_id == "pm_02")
    mj = next(s.ground_truth_scene for s in samples if s.sample_id == "mj_02")

    pm_frames, pm_meta = render_scene_video_frames(pm, n_frames=8, size=128)
    mj_frames, mj_meta = render_scene_video_frames(mj, n_frames=8, size=128)

    assert pm_frames.shape == (8, 128, 128, 3) and pm_frames.dtype == np.uint8
    assert mj_frames.shape == (8, 128, 128, 3) and mj_frames.dtype == np.uint8
    # Verify real physical motion occurred across frames!
    assert float(np.abs(pm_frames[-1].astype(np.float32) - pm_frames[0].astype(np.float32)).mean()) > 0.1
    assert float(np.abs(mj_frames[-1].astype(np.float32) - mj_frames[0].astype(np.float32)).mean()) > 0.1
    assert pm_meta["peak_speed"] > 0.1
    assert mj_meta["peak_speed"] > 0.1


def test_latent_divergence_identity_and_orthogonal() -> None:
    a = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    b = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    assert latent_divergence(a, a)["cosine_dist"] == 0.0
    assert abs(latent_divergence(a, b)["cosine_dist"] - 1.0) < 1e-5
