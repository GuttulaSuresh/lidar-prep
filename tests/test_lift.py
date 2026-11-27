"""Step 3: road-plane scale recovery and back-projection, checked on exact synthetic depth."""

import numpy as np

from lidar_prep import lift as LF
from lidar_prep import video as V
from lidar_prep.scene import default_boxes


def _frame(w=160, h=90, hfov=90.0, cam_h=1.5):
    rays, _ = V.camera_rays(w, h, hfov)
    img, truth = V.render_frame(default_boxes(np.random.default_rng(7)), np.array([0.0, -1.6, cam_h]), rays, w, h,
                                np.random.default_rng(0))
    return img, truth, LF.intrinsics(w, h, hfov)


def test_road_scale_recovers_unknown_scale_and_offset():
    img, truth, cam = _frame()
    # A "model" that knows depth only up to scale 0.37 and offset 0.05 in inverse depth.
    rel = np.where(truth > 0, (1 / np.maximum(truth, 1e-6) - 0.05) / 0.37, -0.05 / 0.37).astype(np.float32)
    s, t, share = LF.road_scale(rel, cam, 1.5, np.random.default_rng(0))
    assert abs(s - 0.37) < 0.01 and abs(t - 0.05) < 0.005 and share > 0.8
    z = LF.metric_depth(rel, s, t, 80.0)
    valid = (truth > 0) & (truth < 80)
    assert np.median(np.abs(z[valid] - truth[valid]) / truth[valid]) < 0.01
    assert (z[truth == 0] == 0).all()  # sky stays empty


def test_back_projection_puts_road_at_zero_and_objects_where_placed():
    img, truth, cam = _frame()
    z = np.where(truth < 80, truth, 0).astype(np.float32)
    pts, grey = LF.back_project(z, img, cam, 1.5, stride=1)
    assert len(pts) == int((z > 0).sum()) and grey.min() >= 0 and grey.max() <= 1
    low = pts[pts[:, 0] < 8]
    assert np.median(np.abs(low[:, 2])) < 0.05  # near points are mostly road, at z ≈ 0
    car = next(b for b in default_boxes(np.random.default_rng(7)) if b.kind == "car" and b.lo[1] < -1.6 < b.hi[1])
    ahead = pts[(np.abs(pts[:, 1]) < 0.3) & (pts[:, 2] > 0.3) & (pts[:, 2] < 1.4)]
    assert abs(ahead[:, 0].min() - car.lo[0]) < 0.3  # the car in our lane is where we put it
