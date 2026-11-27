"""Step 2 of video -> point cloud: a depth map for every frame, from one camera.

    lidar-prep depth FRAMES_DIR [--gt TEST_CLIP_DIR] [--size 518] [--provider cpu|coreml]

Model: Depth Anything V2 Small (Yang et al., NeurIPS 2024), Apache-2.0, run as ONNX with
ONNX Runtime 1.23.2 (the last release with Intel-Mac wheels; PyTorch stopped at 2.2.2).

The model gives *relative inverse depth*: bigger means closer, with an unknown scale and
offset per image. Step 3 turns it into metres from the camera height and the road plane.
Here, with --gt, we grade it the standard way for relative models: fit the best scale and
offset against the true depth per frame, then report AbsRel and δ<1.25 within 80 m.

Writes rel_NNNN.npy (float32, frame size) and depth_NNNN.png (colour preview) per frame,
plus depth.json with timings and, with --gt, the scores.
"""

import json
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
MODEL = ROOT / "models" / "depth-anything-v2-small.onnx"
MODEL_URL = ("https://huggingface.co/onnx-community/depth-anything-v2-small/resolve/"
             "4472b7362082ad9968fee890ca0f1e5aca36b93d/onnx/model.onnx")
MODEL_SHA256 = "afb6a5c28f3b6bf1618c6e43f02073ef9dfdc70e937502d51603e57b0a1df10c"
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
MAX_EVAL_DEPTH = 80.0


def check_model(path: Path = MODEL) -> Path:
    import hashlib

    if not path.is_file():
        raise FileNotFoundError(f"model not found at {path}. Download it:\n  mkdir -p models && curl -L -o {path} '{MODEL_URL}'")
    h = hashlib.sha256(path.read_bytes()).hexdigest()
    if h != MODEL_SHA256:
        raise ValueError(f"model checksum mismatch ({h[:12]}…); re-download from {MODEL_URL}")
    return path


class DepthModel:
    def __init__(self, size: int = 518, provider: str = "cpu", path: Path = MODEL):
        import onnxruntime as ort

        providers = ["CoreMLExecutionProvider", "CPUExecutionProvider"] if provider == "coreml" else ["CPUExecutionProvider"]
        self.session = ort.InferenceSession(str(check_model(path)), providers=providers)
        self.size = size

    def _input_shape(self, h: int, w: int) -> tuple[int, int]:
        """Short side = size, both sides rounded to a multiple of 14 (the ViT patch)."""
        scale = self.size / min(h, w)
        return max(14, int(round(h * scale / 14)) * 14), max(14, int(round(w * scale / 14)) * 14)

    def predict(self, bgr: np.ndarray) -> np.ndarray:
        """Relative inverse depth at the frame's own resolution (bigger = closer)."""
        import cv2

        h, w = bgr.shape[:2]
        ih, iw = self._input_shape(h, w)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        x = cv2.resize(rgb, (iw, ih), interpolation=cv2.INTER_CUBIC).astype(np.float32) / 255.0
        x = ((x - MEAN) / STD).transpose(2, 0, 1)[None]
        out = self.session.run(None, {"pixel_values": x})[0][0]
        return cv2.resize(out, (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float32)


def align_to_truth(rel: np.ndarray, truth: np.ndarray, max_depth: float = MAX_EVAL_DEPTH) -> tuple[np.ndarray, np.ndarray]:
    """Least-squares scale+offset in inverse-depth space against true depth. Returns (depth_m, valid_mask)."""
    valid = (truth > 0) & (truth <= max_depth)
    a = np.stack([rel[valid], np.ones(valid.sum())], axis=1)
    s, t = np.linalg.lstsq(a, 1.0 / truth[valid], rcond=None)[0]
    inv = s * rel + t
    depth = np.where(inv > 1e-4, 1.0 / np.maximum(inv, 1e-4), 1e4)
    return depth.astype(np.float32), valid


BANDS = ((0, 10), (10, 20), (20, 40), (40, 80))


def scores(pred: np.ndarray, truth: np.ndarray, valid: np.ndarray) -> dict:
    """Standard monocular-depth metrics. Predictions are clamped to the eval range first
    (KITTI convention), since a near-zero fitted inverse depth would otherwise explode."""
    p, g = np.clip(pred[valid], 1e-3, MAX_EVAL_DEPTH), truth[valid]
    ratio = np.maximum(p / g, g / p)
    out = {"abs_rel": float(np.mean(np.abs(p - g) / g)), "delta1": float(np.mean(ratio < 1.25)),
           "rmse_m": float(np.sqrt(np.mean((p - g) ** 2)))}
    for lo, hi in BANDS:
        m = (g > lo) & (g <= hi)
        out[f"abs_rel_{lo}_{hi}m"] = float(np.mean(np.abs(p[m] - g[m]) / g[m])) if m.any() else None
    return out


def preview(rel: np.ndarray) -> np.ndarray:
    import cv2

    lo, hi = np.percentile(rel, [2, 98])
    norm = np.clip((rel - lo) / max(hi - lo, 1e-6), 0, 1)
    return cv2.applyColorMap((norm * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)


def run(frames_dir: str | Path, out_dir: str | Path | None = None, gt_dir: str | Path | None = None,
        size: int = 518, provider: str = "cpu") -> dict:
    import cv2

    frames_dir = Path(frames_dir)
    info = json.loads((frames_dir / "frames.json").read_text())
    out = Path(out_dir) if out_dir else frames_dir / "depth"
    out.mkdir(parents=True, exist_ok=True)
    model = DepthModel(size, provider)
    cam = json.loads((Path(gt_dir) / "camera.json").read_text()) if gt_dir else None

    per_frame, times = [], []
    for k, f in enumerate(info["frames"]):
        bgr = cv2.imread(str(frames_dir / f["file"]))
        t0 = time.perf_counter()
        rel = model.predict(bgr)
        times.append((time.perf_counter() - t0) * 1000)
        np.save(out / f"rel_{k:04d}.npy", rel)
        cv2.imwrite(str(out / f"depth_{k:04d}.png"), preview(rel))
        row = {"file": f["file"], "time_s": f["time_s"], "ms": round(times[-1], 1)}
        if cam:
            gt_index = int(round(f["time_s"] * cam["fps"]))
            truth = np.load(Path(gt_dir) / f"depth_{gt_index:04d}.npy")
            pred, valid = align_to_truth(rel, truth)
            row.update({k2: (round(v, 4) if v is not None else None) for k2, v in scores(pred, truth, valid).items()})
            sky = truth == 0
            # Sanity: the model should call sky farther (smaller inverse depth) than the road.
            row["sky_farther_than_road"] = bool(rel[sky].mean() < rel[truth > 0].mean()) if sky.any() else None
        per_frame.append(row)

    summary = {
        "model": "Depth Anything V2 Small (Apache-2.0), ONNX", "provider": provider, "input_short_side": size,
        "frames": len(per_frame), "ms_per_frame_median": round(float(np.median(times)), 1),
        "ms_first_frame": round(times[0], 1),
    }
    if cam:
        keys = ["abs_rel", "delta1", "rmse_m"] + [f"abs_rel_{lo}_{hi}m" for lo, hi in BANDS]
        for key in keys:
            vals = [r[key] for r in per_frame if r.get(key) is not None]
            summary[f"{key}_mean"] = round(float(np.mean(vals)), 4) if vals else None
        summary["sky_farther_than_road_all"] = all(r["sky_farther_than_road"] is not False for r in per_frame)
        summary["eval"] = f"per-frame scale+offset fit to true depth, pixels with depth <= {MAX_EVAL_DEPTH:.0f} m"
    (out / "depth.json").write_text(json.dumps({"summary": summary, "frames": per_frame}, indent=1))
    return {"summary": summary, "frames": per_frame, "out": str(out)}
