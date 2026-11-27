"""The preprocessing chain: crop -> voxel downsample -> ground removal -> cluster -> boxes.

Each stage is a plain function on NumPy arrays so it can be timed on its own and,
later, swapped for a hardware-accelerated version one stage at a time.
"""

import time
from dataclasses import dataclass, field

import numpy as np
from sklearn.cluster import DBSCAN

# Which class of hardware each stage suits, judged from the shape of the work
# (vendor-neutral, not a benchmark). See hw/ for an open-source FPGA model of crop.
HW_FIT = {
    "crop": ("streaming logic (FPGA)", "per-point compares, streams at line rate, no memory reuse"),
    "voxel": ("streaming logic (FPGA)", "fixed-point binning plus hashing, a regular streaming pattern"),
    "ground": ("parallel accelerator (FPGA / DSP / GPU)", "many plane hypotheses scored in parallel over the same points"),
    "cluster": ("CPU", "irregular neighbour searches, data-dependent memory access"),
    "boxes": ("CPU", "tiny, branchy, per-object work"),
}


@dataclass
class StageResult:
    name: str
    ms: float
    points_in: int
    points_out: int


@dataclass
class PipelineResult:
    cropped: np.ndarray
    voxels: np.ndarray
    ground_mask: np.ndarray  # over voxels
    cluster_ids: np.ndarray  # over non-ground voxels, -1 = noise
    boxes: list[dict]
    stages: list[StageResult] = field(default_factory=list)

    @property
    def objects(self) -> np.ndarray:
        return self.voxels[~self.ground_mask]


def crop_mask(points: np.ndarray, x=(0.5, 80.0), y=(-15.0, 15.0), z=(-1.0, 5.0)) -> np.ndarray:
    """Mask of points inside the region of interest in front of the vehicle."""
    return (
        (points[:, 0] >= x[0]) & (points[:, 0] <= x[1])
        & (points[:, 1] >= y[0]) & (points[:, 1] <= y[1])
        & (points[:, 2] >= z[0]) & (points[:, 2] <= z[1])
    )


def crop(points: np.ndarray, **roi) -> np.ndarray:
    """Keep the region of interest in front of the vehicle."""
    return points[crop_mask(points, **roi)]


def voxel_downsample(points: np.ndarray, size: float = 0.15) -> np.ndarray:
    """Replace all points in each size^3 cube with their centroid."""
    if len(points) == 0:
        return points
    keys = np.floor(points / size).astype(np.int64)
    _, inverse, counts = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
    inverse = inverse.reshape(-1)
    sums = np.zeros((len(counts), 3), dtype=np.float64)
    np.add.at(sums, inverse, points)
    return (sums / counts[:, None]).astype(np.float32)


def ground_ransac(
    points: np.ndarray,
    iterations: int = 120,
    threshold: float = 0.10,
    max_tilt_deg: float = 10.0,
    seed: int = 0,
) -> np.ndarray:
    """RANSAC plane fit restricted to near-horizontal planes. Returns a ground mask."""
    rng = np.random.default_rng(seed)
    n = len(points)
    if n < 3:
        return np.zeros(n, dtype=bool)
    # Ground is low: sample hypotheses from the lowest 40% so walls can't win.
    low = np.flatnonzero(points[:, 2] <= np.quantile(points[:, 2], 0.4))
    min_nz = np.cos(np.radians(max_tilt_deg))
    best_mask, best_count = np.zeros(n, dtype=bool), -1
    for _ in range(iterations):
        p = points[rng.choice(low, 3, replace=False)]
        normal = np.cross(p[1] - p[0], p[2] - p[0])
        norm = np.linalg.norm(normal)
        if norm < 1e-9:
            continue
        normal /= norm
        if abs(normal[2]) < min_nz:
            continue
        dist = np.abs((points - p[0]) @ normal)
        mask = dist < threshold
        count = int(mask.sum())
        if count > best_count:
            best_mask, best_count = mask, count
    return best_mask


def cluster(points: np.ndarray, eps: float = 0.6, min_samples: int = 5) -> np.ndarray:
    """Euclidean clustering via DBSCAN. Returns a cluster id per point, -1 for noise."""
    if len(points) == 0:
        return np.zeros(0, dtype=np.int32)
    return DBSCAN(eps=eps, min_samples=min_samples).fit_predict(points).astype(np.int32)


def bounding_boxes(points: np.ndarray, ids: np.ndarray, min_points: int = 8) -> list[dict]:
    """Axis-aligned box per cluster with a rough size-based class guess."""
    out = []
    for cid in np.unique(ids):
        if cid < 0:
            continue
        p = points[ids == cid]
        if len(p) < min_points:
            continue
        lo, hi = p.min(axis=0), p.max(axis=0)
        size = hi - lo
        footprint = max(size[0], size[1])
        if size[2] > 4.5 or footprint > 12:
            guess = "structure"
        elif footprint > 6:
            guess = "truck"
        elif footprint > 2.5:
            guess = "car"
        elif footprint < 0.9 and size[2] > 3.0:
            guess = "pole"
        elif footprint < 1.2 and size[2] > 1.2:
            guess = "person"
        else:
            guess = "object"
        out.append({"id": int(cid), "lo": lo.round(3).tolist(), "hi": hi.round(3).tolist(), "points": int(len(p)), "guess": guess})
    return out


def run(points: np.ndarray, voxel_size: float = 0.15) -> PipelineResult:
    """Run every stage, timing each with perf_counter."""
    stages: list[StageResult] = []

    def timed(name, fn, n_in):
        t0 = time.perf_counter()
        out = fn()
        ms = (time.perf_counter() - t0) * 1000
        return out, ms, n_in

    cropped, ms, n = timed("crop", lambda: crop(points), len(points))
    stages.append(StageResult("crop", ms, n, len(cropped)))

    voxels, ms, n = timed("voxel", lambda: voxel_downsample(cropped, voxel_size), len(cropped))
    stages.append(StageResult("voxel", ms, n, len(voxels)))

    ground, ms, n = timed("ground", lambda: ground_ransac(voxels), len(voxels))
    stages.append(StageResult("ground", ms, n, int((~ground).sum())))

    objects = voxels[~ground]
    ids, ms, n = timed("cluster", lambda: cluster(objects), len(objects))
    stages.append(StageResult("cluster", ms, n, int(len(set(ids.tolist()) - {-1}))))

    boxes, ms, n = timed("boxes", lambda: bounding_boxes(objects, ids), int(len(set(ids.tolist()) - {-1})))
    stages.append(StageResult("boxes", ms, n, len(boxes)))

    return PipelineResult(cropped, voxels, ground, ids, boxes, stages)
