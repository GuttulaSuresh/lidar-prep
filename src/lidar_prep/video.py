"""Camera video in, numbered frames out: step 1 of turning video into a point cloud.

    lidar-prep frames VIDEO --fps 2 --out DIR     extract frames as PNG + frames.json
    lidar-prep test-video --out DIR               render a synthetic dashcam clip of the
                                                  street, with exact per-pixel depth

The test clip is ray-cast from the same scene as the lidar scan, through a pinhole
camera driving forward. Every frame gets a ground-truth depth map (``depth_NNNN.npy``,
metres along the camera's forward axis, 0 = sky), so a depth model can be graded later.

Uses OpenCV (opencv-python-headless, Apache-2.0) for reading and writing video.
"""

import json
from pathlib import Path

import numpy as np

from .scene import _hit_boxes, default_boxes

KIND_COLOUR = {  # BGR, 0..1
    "car": None,  # per-car colour below
    "truck": (0.25, 0.45, 0.75),
    "person": (0.35, 0.3, 0.75),
    "pole": (0.55, 0.55, 0.55),
    "wall": (0.62, 0.66, 0.7),
}
CAR_COLOURS = [(0.8, 0.3, 0.2), (0.2, 0.2, 0.75), (0.85, 0.85, 0.85), (0.15, 0.15, 0.15), (0.2, 0.6, 0.3), (0.1, 0.6, 0.85), (0.5, 0.5, 0.55)]


def camera_rays(width: int, height: int, hfov_deg: float) -> tuple[np.ndarray, float]:
    """Unit ray per pixel in the vehicle frame (x forward, y left, z up). Returns (rays, fx)."""
    fx = (width / 2) / np.tan(np.radians(hfov_deg) / 2)
    u, v = np.meshgrid(np.arange(width) + 0.5, np.arange(height) + 0.5)
    d = np.stack([np.full_like(u, fx), -(u - width / 2), -(v - height / 2)], axis=-1).reshape(-1, 3)
    return d / np.linalg.norm(d, axis=1, keepdims=True), fx


def render_frame(boxes, origin, rays, width, height, rng):
    """Ray-cast one frame. Returns (BGR uint8 image, depth float32 metres along +x, 0 for sky)."""
    t_box, box_id = _hit_boxes(origin, rays, boxes)
    with np.errstate(divide="ignore"):
        t_ground = np.where(rays[:, 2] < 0, -origin[2] / rays[:, 2], np.inf)
    ground = t_ground < t_box
    t = np.where(ground, t_ground, t_box)
    hit = np.isfinite(t) & (t < 200)
    p = origin + rays * np.where(hit, t, 0)[:, None]

    img = np.zeros((len(rays), 3))
    # Sky: vertical gradient.
    sky_v = np.clip(rays[:, 2] * 3 + 0.3, 0, 1)
    img[:] = np.stack([0.95 - 0.1 * sky_v, 0.8 - 0.15 * sky_v, 0.6 - 0.25 * sky_v], axis=1)

    # Road: asphalt speckle, white lane lines at y = ±1.75 m and dashed centre at y = 0.
    g = hit & ground
    asphalt = 0.32 + 0.06 * rng.standard_normal(g.sum())
    road = np.repeat(asphalt[:, None], 3, axis=1)
    gy, gx = p[g, 1], p[g, 0]
    lane = (np.abs(np.abs(gy) - 5.0) < 0.08) | ((np.abs(gy) < 0.07) & ((gx % 6) < 3))
    road[lane] = 0.9
    sidewalk = np.abs(gy) > 6.2
    road[sidewalk] = road[sidewalk] * 0.6 + 0.3
    img[g] = road

    # Boxes: colour by kind, shaded by which face was hit.
    b = hit & ~ground
    light = np.array([0.4, 0.5, 0.75])
    for k in np.unique(box_id[b]):
        sel = b & (box_id == k)
        box = boxes[k - 1]
        lo, hi = np.array(box.lo), np.array(box.hi)
        q = p[sel]
        dist = np.stack([np.abs(q - lo), np.abs(q - hi)], axis=2)  # (n, 3, 2)
        flat = dist.reshape(len(q), 6).argmin(axis=1)
        axis, side = flat // 2, flat % 2
        normal = np.zeros((len(q), 3))
        normal[np.arange(len(q)), axis] = np.where(side == 0, -1.0, 1.0)
        shade = 0.45 + 0.55 * np.clip(normal @ light, 0, 1)
        base = np.array(KIND_COLOUR[box.kind] or CAR_COLOURS[k % len(CAR_COLOURS)])
        col = base[None, :] * shade[:, None]
        if box.kind == "wall":  # windows
            win = ((q[:, 0] % 4) < 2.2) & ((q[:, 2] % 3) > 1.2) & (q[:, 2] > 1)
            col[win] *= 0.45
        if box.kind == "car":  # dark windows on the upper third
            col[q[:, 2] > box.hi[2] * 0.62] *= 0.35
        img[sel] = col

    # Distance haze, then sensor noise.
    haze = np.clip(np.where(hit, t, 200) / 220, 0, 1)[:, None] ** 1.5
    img = img * (1 - haze) + np.array([0.9, 0.8, 0.7]) * haze
    img = np.clip(img + 0.015 * rng.standard_normal(img.shape), 0, 1)

    depth = np.where(hit, t * rays[:, 0], 0).astype(np.float32)
    return (img.reshape(height, width, 3) * 255).astype(np.uint8), depth.reshape(height, width)


def render_test_video(out_dir: str | Path, seconds: float = 5.0, fps: int = 10, width: int = 640, height: int = 360,
                      hfov_deg: float = 90.0, cam_height: float = 1.5, speed_mps: float = 4.0, seed: int = 7) -> dict:
    import cv2

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    boxes = default_boxes(np.random.default_rng(seed))
    rays, fx = camera_rays(width, height, hfov_deg)
    n = int(round(seconds * fps))
    writer = cv2.VideoWriter(str(out / "dashcam.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    if not writer.isOpened():
        raise RuntimeError("OpenCV could not open an mp4 writer")
    for i in range(n):
        origin = np.array([i * speed_mps / fps, -1.6, cam_height])  # driving in our lane
        img, depth = render_frame(boxes, origin, rays, width, height, rng)
        writer.write(img)
        np.save(out / f"depth_{i:04d}.npy", depth)
    writer.release()
    camera = {"width": width, "height": height, "hfov_deg": hfov_deg, "fx": fx, "fy": fx, "cx": width / 2, "cy": height / 2,
              "height_m": cam_height, "fps": fps, "frames": n, "speed_mps": speed_mps,
              "depth": "depth_NNNN.npy: metres along the forward axis, 0 = sky"}
    (out / "camera.json").write_text(json.dumps(camera, indent=1))
    return camera


def extract_frames(video: str | Path, out_dir: str | Path, fps: float = 2.0, max_frames: int | None = None) -> dict:
    """Save frames at a steady rate as frame_NNNN.png, plus frames.json with timestamps."""
    import cv2

    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise RuntimeError(f"could not open video {video}")
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    step = 1.0 / fps if fps > 0 else 0.0
    next_t, idx, saved = 0.0, 0, []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0 if src_fps <= 0 else idx / src_fps
        if t + 1e-6 >= next_t:
            name = f"frame_{len(saved):04d}.png"
            cv2.imwrite(str(out / name), frame)
            saved.append({"file": name, "time_s": round(t, 4), "source_index": idx})
            next_t += step
            if max_frames and len(saved) >= max_frames:
                break
        idx += 1
    cap.release()
    if not saved:
        raise RuntimeError(f"no frames could be read from {video}")
    info = {"video": Path(video).name, "source_fps": src_fps, "source_frames": total, "width": width, "height": height,
            "extract_fps": fps, "frames": saved}
    (out / "frames.json").write_text(json.dumps(info, indent=1))
    return info
