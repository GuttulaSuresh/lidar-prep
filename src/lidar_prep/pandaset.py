"""Load one PandaSet lidar frame into the pipeline's frame.

PandaSet (Xiao et al., 2021, CC BY 4.0) stores each frame as ``lidar/NN.pkl.gz``,
a pickled pandas DataFrame with columns x, y, z (world coordinates, metres),
i (intensity 0..255), t (timestamp) and d (0 = 360° lidar, 1 = forward lidar).
``lidar/poses.json`` holds one sensor pose per frame: a world position and a
heading quaternion (w, x, y, z). See the official devkit docs for the format.

The pipeline wants a sensor-centred frame with x forward, y left, z up and the
ground near z = 0. We get there in three moves:

1. Subtract the sensor position, so the sensor sits at the origin.
2. Rotate about z so the vehicle's direction of travel is +x. The direction comes
   from the change in position between this frame and its neighbour, so no
   assumption about the sensor's own axis convention is needed. When the vehicle
   is stopped we fall back to the quaternion's yaw.
3. Shift z so the ground sits near 0, estimated from the low points around the car.

Security note: a pickle file runs code when loaded. Only load files you
downloaded from the official PandaSet source.
"""

import json
from pathlib import Path

import numpy as np

MIN_MOTION_M = 0.2  # below this, the car counts as stopped and we use the quaternion


def _yaw_from_quaternion(q: dict) -> float:
    w, x, y, z = q["w"], q["x"], q["y"], q["z"]
    return float(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))


def _heading(poses: list[dict], frame: int) -> float:
    """Direction of travel (radians, about world z) at this frame."""
    p = lambda k: np.array([poses[k]["position"]["x"], poses[k]["position"]["y"]])
    nxt = frame + 1 if frame + 1 < len(poses) else frame
    prv = frame - 1 if frame > 0 else frame
    delta = p(nxt) - p(prv)
    if np.linalg.norm(delta) >= MIN_MOTION_M:
        return float(np.arctan2(delta[1], delta[0]))
    return _yaw_from_quaternion(poses[frame]["heading"])


def to_sensor_frame(xyz_world: np.ndarray, poses: list[dict], frame: int) -> np.ndarray:
    pos = poses[frame]["position"]
    local = xyz_world - np.array([pos["x"], pos["y"], pos["z"]])
    yaw = _heading(poses, frame)
    c, s = np.cos(-yaw), np.sin(-yaw)
    rot = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    return local @ rot.T


def ground_offset(points: np.ndarray, radius_m: float = 20.0) -> float:
    """Ground height estimate: 5th percentile of z among points near the car."""
    near = points[np.hypot(points[:, 0], points[:, 1]) < radius_m]
    if len(near) < 100:
        near = points
    return float(np.percentile(near[:, 2], 5))


def load_frame(sequence_dir: str | Path, frame: int = 0, sensor: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """Return (points float32 (N,3), intensity float32 0..1) for one frame.

    sensor: 1 = forward-facing lidar (matches the pipeline's forward crop),
            0 = 360° lidar, -1 = both.
    """
    import pandas as pd  # optional dependency: uv sync --extra pandaset

    seq = Path(sequence_dir)
    lidar = seq / "lidar" if (seq / "lidar").is_dir() else seq
    df = pd.read_pickle(lidar / f"{frame:02d}.pkl.gz")
    if sensor in (0, 1):
        df = df[df["d"] == sensor]
    poses = json.loads((lidar / "poses.json").read_text())

    pts = to_sensor_frame(df[["x", "y", "z"]].to_numpy(np.float64), poses, frame)
    pts[:, 2] -= ground_offset(pts)
    intensity = np.clip(df["i"].to_numpy(np.float64) / 255.0, 0, 1)
    return pts.astype(np.float32), intensity.astype(np.float32)
