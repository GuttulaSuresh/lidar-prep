"""Step 3 of video -> point cloud: lift each depth map into a 3D point cloud in metres.

    lidar-prep lift FRAMES_DIR [--camera camera.json | --hfov 90 --height 1.5] [--gt CLIP_DIR]

This is "pseudo-lidar" (Wang et al., CVPR 2019): treat a camera depth map as if a
lidar had measured it.

The depth model only gives relative inverse depth ``rel`` with an unknown scale s and
offset t per frame (1/Z = s·rel + t). We fix them without any ground truth, from two
things a real dashcam owner knows: the camera's field of view and its height above
the road. For a level camera, a road pixel in image row v sits at

    Z_road(v) = height · fy / (v − cy)

so we take pixels from the lower middle of the image (mostly road), fit s and t to
those rows with RANSAC (cars and kerbs in that region get voted out), and apply the
fit to the whole frame. Then each pixel (u, v) with depth Z becomes

    x = Z,  y = −(u − cx)·Z / fx,  z = height − (v − cy)·Z / fy      (x fwd, y left, z up)

Sky and anything past max_range is dropped. Clouds are written as binary .ply, which
the viewer and ``lidar-prep build --file`` read directly. With --gt the metric depth is
scored against the true depth with no help from it.
"""

import json
from pathlib import Path

import numpy as np

from .depth import BANDS, scores


def intrinsics(width: int, height: int, hfov_deg: float) -> dict:
    fx = (width / 2) / np.tan(np.radians(hfov_deg) / 2)
    return {"fx": fx, "fy": fx, "cx": width / 2, "cy": height / 2}


def road_scale(rel: np.ndarray, cam: dict, cam_height: float, rng: np.random.Generator,
               rows_from: float = 0.70, cols: tuple[float, float] = (0.25, 0.75), iters: int = 200,
               tol: float = 0.08) -> tuple[float, float, float]:
    """Fit 1/Z = s·rel + t on likely-road pixels with RANSAC. Returns (s, t, inlier share)."""
    h, w = rel.shape
    v0 = max(int(h * rows_from), int(cam["cy"]) + 2)
    vs, us = np.mgrid[v0:h, int(w * cols[0]):int(w * cols[1])]
    vs, us = vs.ravel(), us.ravel()
    inv_road = (vs + 0.5 - cam["cy"]) / (cam_height * cam["fy"])  # 1 / Z_road(v)
    r = rel[vs, us]
    best, best_n = (None, None), -1
    for _ in range(iters):
        i, j = rng.choice(len(r), 2, replace=False)
        if abs(r[i] - r[j]) < 1e-6:
            continue
        s = (inv_road[i] - inv_road[j]) / (r[i] - r[j])
        t = inv_road[i] - s * r[i]
        if s <= 0:
            continue  # bigger rel must mean closer
        resid = np.abs((s * r + t) / inv_road - 1)
        n = int((resid < tol).sum())
        if n > best_n:
            best, best_n = (s, t), n
    s, t = best
    inl = np.abs((s * r + t) / inv_road - 1) < tol
    a = np.stack([r[inl], np.ones(inl.sum())], axis=1)
    s, t = np.linalg.lstsq(a, inv_road[inl], rcond=None)[0]  # refit on inliers
    return float(s), float(t), float(inl.mean())


def metric_depth(rel: np.ndarray, s: float, t: float, max_range: float) -> np.ndarray:
    inv = s * rel + t
    z = np.where(inv > 1.0 / max_range, 1.0 / np.maximum(inv, 1e-9), 0.0)
    return z.astype(np.float32)  # 0 = sky / too far


def back_project(z: np.ndarray, bgr: np.ndarray, cam: dict, cam_height: float, stride: int = 2):
    h, w = z.shape
    vs, us = np.mgrid[0:h:stride, 0:w:stride]
    zz = z[vs, us]
    keep = zz > 0
    u, v, d = us[keep] + 0.5, vs[keep] + 0.5, zz[keep]
    pts = np.stack([d, -(u - cam["cx"]) * d / cam["fx"], cam_height - (v - cam["cy"]) * d / cam["fy"]], axis=1)
    grey = bgr[vs, us][keep].mean(axis=1) / 255.0
    return pts.astype(np.float32), grey.astype(np.float32)


def run(frames_dir: str | Path, depth_dir: str | Path | None = None, out_dir: str | Path | None = None,
        camera: str | Path | None = None, hfov_deg: float | None = None, cam_height: float | None = None,
        gt_dir: str | Path | None = None, max_range: float = 80.0, stride: int = 2) -> dict:
    import cv2

    from . import cloudio

    frames_dir = Path(frames_dir)
    depth_dir = Path(depth_dir) if depth_dir else frames_dir / "depth"
    out = Path(out_dir) if out_dir else frames_dir / "clouds"
    out.mkdir(parents=True, exist_ok=True)
    info = json.loads((frames_dir / "frames.json").read_text())
    cam_file = json.loads(Path(camera).read_text()) if camera else {}
    hfov = hfov_deg or cam_file.get("hfov_deg")
    height_m = cam_height or cam_file.get("height_m")
    if not hfov or not height_m:
        raise ValueError("need the camera's horizontal field of view and mounting height (--hfov, --height, or --camera)")
    cam = intrinsics(info["width"], info["height"], hfov)
    gt_cam = json.loads((Path(gt_dir) / "camera.json").read_text()) if gt_dir else None
    rng = np.random.default_rng(0)

    rows = []
    for k, f in enumerate(info["frames"]):
        rel = np.load(depth_dir / f"rel_{k:04d}.npy")
        bgr = cv2.imread(str(frames_dir / f["file"]))
        s, t, road_share = road_scale(rel, cam, height_m, rng)
        z = metric_depth(rel, s, t, max_range)
        pts, grey = back_project(z, bgr, cam, height_m, stride)
        name = f"cloud_{k:04d}.ply"
        cloudio.write_file(out / name, pts, grey)
        row = {"file": name, "time_s": f["time_s"], "points": int(len(pts)), "road_inlier_share": round(road_share, 3)}
        if gt_cam:
            truth = np.load(Path(gt_dir) / f"depth_{int(round(f['time_s'] * gt_cam['fps'])):04d}.npy")
            valid = (truth > 0) & (truth <= max_range) & (z > 0)
            sc = scores(z, truth, valid)
            row.update({key: (round(v, 4) if v is not None else None) for key, v in sc.items()})
            row["sky_kept_as_points"] = float(((truth == 0) & (z > 0)).mean())
        rows.append(row)

    summary = {"frames": len(rows), "hfov_deg": hfov, "height_m": height_m, "max_range_m": max_range, "stride": stride,
               "points_per_frame_median": int(np.median([r["points"] for r in rows])),
               "scale_from": "road plane + camera height (no ground truth)"}
    if gt_cam:
        keys = ["abs_rel", "delta1", "rmse_m"] + [f"abs_rel_{lo}_{hi}m" for lo, hi in BANDS] + ["sky_kept_as_points"]
        for key in keys:
            vals = [r[key] for r in rows if r.get(key) is not None]
            summary[f"{key}_mean"] = round(float(np.mean(vals)), 4) if vals else None
    (out / "clouds.json").write_text(json.dumps({"summary": summary, "frames": rows}, indent=1))
    return {"summary": summary, "frames": rows, "out": str(out)}
