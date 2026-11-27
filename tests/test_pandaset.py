"""Round-trip test for the PandaSet loader on a fixture in PandaSet's documented format.

We take the synthetic scan (sensor frame, x forward, ground at z=0), push it into
a made-up world frame with a known pose, write it the way PandaSet does, then
check the loader brings it back. This tests the transform logic, not real data.
"""

import json

import numpy as np
import pandas as pd

from lidar_prep import pandaset as PS
from lidar_prep import pipeline as P
from lidar_prep.scene import SENSOR_HEIGHT, generate_scan


def _quat_yaw(yaw: float) -> dict:
    return {"w": float(np.cos(yaw / 2)), "x": 0.0, "y": 0.0, "z": float(np.sin(yaw / 2))}


def write_fixture(tmp_path, yaw=np.radians(37.0), origin=(512.3, -88.1, 14.2), moving=True):
    scan = generate_scan(seed=11)
    # Sensor frame -> world: ground at z=0 means the sensor sits at SENSOR_HEIGHT.
    sensor_pts = scan.points.astype(np.float64) - np.array([0, 0, SENSOR_HEIGHT])
    c, s = np.cos(yaw), np.sin(yaw)
    rot = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    world = sensor_pts @ rot.T + np.array(origin)

    lidar = tmp_path / "lidar"
    lidar.mkdir()
    n = len(world)
    df = pd.DataFrame({
        "x": world[:, 0], "y": world[:, 1], "z": world[:, 2],
        "i": scan.intensity * 255.0, "t": np.full(n, 1.557e9), "d": np.ones(n, dtype=int),
    })
    # A few 360° lidar points (d=0) that the default sensor filter must drop.
    extra = pd.DataFrame({"x": [0.0] * 5, "y": [0.0] * 5, "z": [0.0] * 5, "i": [0.0] * 5, "t": [0.0] * 5, "d": [0] * 5})
    pd.concat([df, extra], ignore_index=True).to_pickle(lidar / "00.pkl.gz")

    step = 1.5 if moving else 0.0
    poses = []
    for k in range(2):
        poses.append({
            "position": {"x": origin[0] + k * step * c, "y": origin[1] + k * step * s, "z": origin[2]},
            # Deliberately rotate the quaternion 90° away from travel when moving,
            # to prove the loader trusts motion over the sensor's axis convention.
            "heading": _quat_yaw(yaw + (np.pi / 2 if moving else 0.0)),
        })
    (lidar / "poses.json").write_text(json.dumps(poses))
    return scan


def test_round_trip_moving_vehicle(tmp_path):
    scan = write_fixture(tmp_path)
    pts, inten = PS.load_frame(tmp_path, 0)
    assert len(pts) == len(scan.points)  # d=0 points dropped
    assert np.allclose(inten, np.clip(scan.intensity, 0, 1), atol=1e-6)
    # Ground offset is estimated, so allow a few cm in z; x and y must be exact.
    assert np.allclose(pts[:, :2], scan.points[:, :2], atol=1e-3)
    assert np.abs(np.median(pts[:, 2] - scan.points[:, 2])) < 0.05


def test_stopped_vehicle_falls_back_to_quaternion(tmp_path):
    scan = write_fixture(tmp_path, moving=False)
    pts, _ = PS.load_frame(tmp_path, 0)
    assert np.allclose(pts[:, :2], scan.points[:, :2], atol=1e-3)


def test_pipeline_runs_on_loaded_frame(tmp_path):
    write_fixture(tmp_path)
    pts, _ = PS.load_frame(tmp_path, 0)
    res = P.run(pts)
    assert len(res.boxes) >= 10
