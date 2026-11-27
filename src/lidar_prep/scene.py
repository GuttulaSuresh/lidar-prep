"""Synthetic forward-facing lidar scan of a street scene.

The sensor sits at (0, 0, SENSOR_HEIGHT) looking down +x. Rays are cast against
a ground plane and a set of axis-aligned boxes (cars, people, poles, walls), so
every point carries the id of what it hit. Label 0 is ground, -1 is noise.
"""

from dataclasses import dataclass

import numpy as np

SENSOR_HEIGHT = 1.8
MAX_RANGE = 200.0


@dataclass(frozen=True)
class Box:
    kind: str
    lo: tuple[float, float, float]
    hi: tuple[float, float, float]


@dataclass
class Scan:
    points: np.ndarray  # (N, 3) float32, vehicle frame, metres
    intensity: np.ndarray  # (N,) float32, 0..1
    labels: np.ndarray  # (N,) int32: 0 ground, -1 noise, k>=1 -> boxes[k-1]
    boxes: list[Box]


def _box(kind: str, x: float, y: float, length: float, width: float, height: float) -> Box:
    return Box(kind, (x - length / 2, y - width / 2, 0.0), (x + length / 2, y + width / 2, height))


def default_boxes(rng: np.random.Generator) -> list[Box]:
    """A street: parked cars both sides, a few moving cars, people, poles, two walls."""
    boxes: list[Box] = []
    for x in (12.0, 19.0, 27.0, 41.0):  # parked cars, right side
        boxes.append(_box("car", x + rng.uniform(-1, 1), -5.2, 4.5, 1.9, 1.5))
    for x in (16.0, 33.0):  # parked cars, left side
        boxes.append(_box("car", x + rng.uniform(-1, 1), 5.2, 4.6, 1.9, 1.6))
    boxes.append(_box("car", 24.0, -1.6, 4.4, 1.8, 1.5))  # car ahead in our lane
    boxes.append(_box("truck", 52.0, 1.8, 9.0, 2.5, 3.4))  # oncoming truck
    for x, y in ((9.0, 7.6), (22.0, -7.4), (30.0, 7.8), (14.5, 2.2)):  # people
        boxes.append(_box("person", x, y, 0.5, 0.5, 1.75))
    for x in (10.0, 30.0, 50.0, 70.0):  # poles
        boxes.append(_box("pole", x, -8.2, 0.3, 0.3, 6.0))
    boxes.append(Box("wall", (5.0, -14.0, 0.0), (90.0, -12.0, 8.0)))
    boxes.append(Box("wall", (5.0, 12.0, 0.0), (90.0, 14.0, 9.0)))
    return boxes


def _ray_dirs(h_fov_deg: float, v_lo_deg: float, v_hi_deg: float, cols: int, rows: int) -> np.ndarray:
    az = np.radians(np.linspace(-h_fov_deg / 2, h_fov_deg / 2, cols))
    el = np.radians(np.linspace(v_lo_deg, v_hi_deg, rows))
    az, el = np.meshgrid(az, el)
    d = np.stack([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)], axis=-1)
    return d.reshape(-1, 3)


def _hit_boxes(origin: np.ndarray, dirs: np.ndarray, boxes: list[Box]) -> tuple[np.ndarray, np.ndarray]:
    """Slab-method ray/AABB test. Returns nearest t and the 1-based box id (0 = none)."""
    best_t = np.full(len(dirs), np.inf)
    best_id = np.zeros(len(dirs), dtype=np.int32)
    with np.errstate(divide="ignore", invalid="ignore"):
        inv = 1.0 / dirs
        for k, b in enumerate(boxes, start=1):
            t1 = (np.array(b.lo) - origin) * inv
            t2 = (np.array(b.hi) - origin) * inv
            t_near = np.nanmax(np.minimum(t1, t2), axis=1)
            t_far = np.nanmin(np.maximum(t1, t2), axis=1)
            hit = (t_far >= np.maximum(t_near, 0)) & (t_near > 0) & (t_near < best_t)
            best_t[hit] = t_near[hit]
            best_id[hit] = k
    return best_t, best_id


def generate_scan(
    seed: int = 7,
    cols: int = 1200,
    rows: int = 64,
    h_fov_deg: float = 120.0,
    v_lo_deg: float = -25.0,
    v_hi_deg: float = 8.0,
    range_noise_m: float = 0.02,
    dropout: float = 0.03,
    noise_points: int = 300,
) -> Scan:
    """Cast cols x rows rays and return the resulting points with ground-truth labels."""
    rng = np.random.default_rng(seed)
    boxes = default_boxes(rng)
    origin = np.array([0.0, 0.0, SENSOR_HEIGHT])
    dirs = _ray_dirs(h_fov_deg, v_lo_deg, v_hi_deg, cols, rows)

    t_box, box_id = _hit_boxes(origin, dirs, boxes)
    with np.errstate(divide="ignore"):
        t_ground = np.where(dirs[:, 2] < 0, -origin[2] / dirs[:, 2], np.inf)
    use_ground = t_ground < t_box
    t = np.where(use_ground, t_ground, t_box)
    labels = np.where(use_ground, 0, box_id)

    keep = np.isfinite(t) & (t < MAX_RANGE) & (rng.random(len(t)) > dropout)
    t, d, labels = t[keep], dirs[keep], labels[keep]
    t = t + rng.normal(0, range_noise_m, len(t))
    pts = origin + d * t[:, None]

    # Intensity: brighter up close, ground darker than objects, a little speckle.
    intensity = np.clip(1.0 / (1.0 + t / 30.0) * np.where(labels == 0, 0.5, 0.9) + rng.normal(0, 0.05, len(t)), 0, 1)

    # Stray returns (dust, rain, multipath) scattered in the field of view.
    nx = rng.uniform(1, 80, noise_points)
    noise = np.stack([nx, rng.uniform(-0.6, 0.6, noise_points) * nx, rng.uniform(0.2, 6, noise_points)], axis=1)

    points = np.vstack([pts, noise]).astype(np.float32)
    intensity = np.concatenate([intensity, rng.uniform(0, 0.2, noise_points)]).astype(np.float32)
    labels = np.concatenate([labels, np.full(noise_points, -1)]).astype(np.int32)
    return Scan(points, intensity, labels, boxes)
