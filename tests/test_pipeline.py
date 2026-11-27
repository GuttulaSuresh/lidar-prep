import numpy as np

from lidar_prep import pipeline as P
from lidar_prep.scene import generate_scan


def test_scene_is_deterministic_and_labelled():
    a, b = generate_scan(seed=3), generate_scan(seed=3)
    assert np.array_equal(a.points, b.points)
    assert len(a.points) > 50_000
    assert len(a.labels) == len(a.points)
    assert set(np.unique(a.labels)) >= {-1, 0, 1}


def test_ground_removal_separates_ground_from_objects():
    scan = generate_scan()
    m = P.crop_mask(scan.points)
    pts, labels = scan.points[m], scan.labels[m]
    ground = P.ground_ransac(pts)
    true_ground = labels == 0
    objects = labels >= 1
    recall = ground[true_ground].mean()
    leak = ground[objects].mean()
    assert recall > 0.95, recall
    assert leak < 0.05, leak


def test_clustering_finds_every_visible_object():
    scan = generate_scan()
    m = P.crop_mask(scan.points)
    pts, labels = scan.points[m], scan.labels[m]
    ground = P.ground_ransac(pts)
    obj_pts, obj_labels = pts[~ground], labels[~ground]
    ids = P.cluster(obj_pts)

    # Road users only: walls legitimately fragment where parked cars shadow them.
    road_users = {"car", "truck", "person", "pole"}
    visible = [
        k for k in np.unique(obj_labels)
        if k >= 1 and scan.boxes[k - 1].kind in road_users and (obj_labels == k).sum() >= 20
    ]
    found = 0
    for k in visible:
        hit = ids[obj_labels == k]
        hit = hit[hit >= 0]
        # The object's points should mostly land in one cluster.
        if len(hit) and np.bincount(hit).max() >= 0.6 * (obj_labels == k).sum():
            found += 1
    assert found == len(visible), (found, len(visible))

    # False objects: clusters made mostly of stray noise returns or ground.
    extra = sum(
        1 for cid in set(ids.tolist()) - {-1} if (obj_labels[ids == cid] >= 1).mean() <= 0.5
    )
    assert extra <= 2, extra


def test_every_stage_reports_timing_and_counts():
    res = P.run(generate_scan().points)
    assert [s.name for s in res.stages] == ["crop", "voxel", "ground", "cluster", "boxes"]
    for s in res.stages:
        assert s.ms >= 0 and s.points_in >= s.points_out >= 0
    assert all(name in P.HW_FIT for name in (s.name for s in res.stages))
    assert len(res.boxes) >= 10


def test_voxel_downsample_reduces_and_preserves_extent():
    pts = generate_scan().points
    v = P.voxel_downsample(pts, 0.2)
    assert len(v) < len(pts)
    assert np.allclose(v.min(axis=0), pts.min(axis=0), atol=0.2)
    assert np.allclose(v.max(axis=0), pts.max(axis=0), atol=0.2)
