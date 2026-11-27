"""Step 2: scoring maths always runs; the model run needs models/ and is skipped without it."""

import numpy as np
import pytest

from lidar_prep import depth as D


def test_alignment_recovers_exact_scale_and_offset():
    truth = np.linspace(2, 60, 400, dtype=np.float32).reshape(20, 20)
    rel = 3.0 / truth + 0.25  # a perfect relative model: inverse depth up to scale+offset
    pred, valid = D.align_to_truth(rel, truth)
    s = D.scores(pred, truth, valid)
    assert s["abs_rel"] < 1e-4 and s["delta1"] == 1.0


def test_scores_clamp_exploding_pixels_and_split_by_distance():
    truth = np.array([5.0, 15.0, 30.0, 60.0])
    pred = np.array([5.0, 15.0, 30.0, 1e6])  # one blown-up far pixel
    s = D.scores(pred, truth, np.ones(4, bool))
    assert s["rmse_m"] < 11  # clamped to 80 m, so 20 m error on one of four pixels
    assert s["abs_rel_0_10m"] == 0 and s["abs_rel_40_80m"] == pytest.approx(20 / 60)


def test_input_shape_is_multiple_of_14():
    m = D.DepthModel.__new__(D.DepthModel)
    m.size = 518
    assert m._input_shape(360, 640) == (518, 924)
    assert all(v % 14 == 0 for v in m._input_shape(1080, 1920))


@pytest.mark.skipif(not D.MODEL.is_file(), reason="model not downloaded (see depth.py MODEL_URL)")
def test_model_runs_and_ranks_near_above_far():
    pytest.importorskip("onnxruntime")
    from lidar_prep import video as V

    rays, _ = V.camera_rays(224, 126, 90.0)
    from lidar_prep.scene import default_boxes

    img, truth = V.render_frame(default_boxes(np.random.default_rng(7)), np.array([0.0, -1.6, 1.5]), rays, 224, 126,
                                np.random.default_rng(0))
    rel = D.DepthModel(size=126).predict(img)
    assert rel.shape == truth.shape
    near, far = (truth > 0) & (truth < 8), truth > 30
    assert rel[near].mean() > rel[far].mean()  # inverse depth: closer is bigger
    pred, valid = D.align_to_truth(rel, truth)
    assert D.scores(pred, truth, valid)["delta1"] > 0.6
