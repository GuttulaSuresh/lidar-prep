"""Step 1 of video -> point cloud: the test clip renders correctly and frames come out at the asked rate."""

import json

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from lidar_prep import video as V  # noqa: E402
from lidar_prep.scene import default_boxes  # noqa: E402


def test_depth_matches_known_geometry():
    """Straight-ahead pixel hits the car parked in our lane at the distance we placed it."""
    w, h = 64, 36
    rays, fx = V.camera_rays(w, h, 90.0)
    boxes = default_boxes(np.random.default_rng(7))
    car = next(b for b in boxes if b.kind == "car" and b.lo[1] < -1.6 < b.hi[1])
    _, depth = V.render_frame(boxes, np.array([0.0, -1.6, 1.0]), rays, w, h, np.random.default_rng(0))
    centre = depth[h // 2, w // 2]
    assert abs(centre - car.lo[0]) < 0.3, (centre, car.lo[0])
    # A pixel well below the horizon hits the road at h / tan(angle).
    v = h - 2
    angle = np.arctan((v + 0.5 - h / 2) / fx)
    assert abs(depth[v, w // 2] - 1.0 / np.tan(angle)) < 0.05


@pytest.fixture(scope="module")
def clip(tmp_path_factory):
    out = tmp_path_factory.mktemp("clip")
    cam = V.render_test_video(out, seconds=1.0, fps=10, width=160, height=90)
    return out, cam


def test_clip_has_video_depth_and_camera(clip):
    out, cam = clip
    assert cam["frames"] == 10
    assert (out / "dashcam.mp4").stat().st_size > 10_000
    depths = sorted(out.glob("depth_*.npy"))
    assert len(depths) == 10
    d = np.load(depths[0])
    assert d.shape == (90, 160)
    sky, road = (d == 0).mean(), (d[60:] > 0).mean()
    assert 0.05 < sky < 0.6 and road > 0.95  # some sky up top, solid ground below
    assert json.loads((out / "camera.json").read_text())["fx"] == pytest.approx(80.0)


def test_extract_frames_at_requested_rate(clip, tmp_path):
    out, _ = clip
    info = V.extract_frames(out / "dashcam.mp4", tmp_path / "frames", fps=5)
    assert [f["time_s"] for f in info["frames"]] == pytest.approx([0.0, 0.2, 0.4, 0.6, 0.8])
    img = cv2.imread(str(tmp_path / "frames" / info["frames"][0]["file"]))
    assert img.shape == (90, 160, 3) and img.std() > 10  # not blank
    assert json.loads((tmp_path / "frames" / "frames.json").read_text())["source_fps"] == pytest.approx(10.0)


def test_bad_video_path_raises(tmp_path):
    with pytest.raises(RuntimeError, match="could not open"):
        V.extract_frames(tmp_path / "missing.mp4", tmp_path / "f")
