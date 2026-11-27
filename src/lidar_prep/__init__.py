"""lidar-prep: a small lidar point-cloud preprocessing demo.

    lidar-prep build [--scenario NAME | --file PATH | --pandaset DIR [--frame N] [--sensor 0|1|-1]]
                                  run the pipeline and write viewer/data.json
    lidar-prep export PATH        write a synthetic scan as .pcd / .ply / .bin / .xyz / .csv
    lidar-prep samples            regenerate the recorded-format test files in samples/
    lidar-prep serve [--port P]   serve the viewer on http://127.0.0.1:P (default 4180)
    lidar-prep test-video [--out DIR]           render a synthetic dashcam clip + true depth
    lidar-prep frames VIDEO [--fps F] [--out DIR]  extract frames as PNG + frames.json
    lidar-prep depth FRAMES_DIR [--gt CLIP_DIR]    depth map per frame (Depth Anything V2 Small)
    lidar-prep lift FRAMES_DIR (--camera F | --hfov D --height M) [--gt CLIP_DIR]
                                  depth maps -> metric point clouds (.ply), "pseudo-lidar"

The server only listens on 127.0.0.1. Besides the static viewer it answers:

    GET  /api/scenarios                  list built-in scenarios and sample files
    GET  /api/run?scenario=NAME          run the pipeline on a scenario, return viewer JSON
    POST /api/upload?name=F&level=1      run it on an uploaded cloud file (body = file bytes)
"""

import argparse
import functools
import http.server
import json
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np

from . import cloudio
from . import pipeline as P
from .scene import generate_scan

ROOT = Path(__file__).resolve().parents[2]
VIEWER = ROOT / "viewer"
SAMPLES = ROOT / "samples"
MAX_UPLOAD = 300 * 1024 * 1024

# Built-in test scenarios: synthetic scans with different sensor and weather settings.
SCENARIOS = {
    "street": ("Synthetic street, 64-beam", dict(seed=7)),
    "street-b": ("Synthetic street, other layout (seed 21)", dict(seed=21)),
    "rain": ("Rain: 12% dropout + 4,000 stray returns", dict(seed=7, dropout=0.12, noise_points=4000)),
    "low-res": ("Low-cost 32-beam sensor", dict(seed=7, rows=32, cols=600)),
    "noisy-range": ("Cheap ranging: 8 cm range noise", dict(seed=7, range_noise_m=0.08)),
}
SAMPLE_FORMATS = (".pcd", ".ply", ".bin", ".csv")
VIDEO_FRAMES = ROOT / "video" / "frames"  # <clip>/clouds/cloud_NNNN.ply from `lidar-prep lift`


def video_clouds() -> list[tuple[str, str]]:
    """(id, label) for every pseudo-lidar cloud made from camera video."""
    out = []
    if VIDEO_FRAMES.is_dir():
        for clip in sorted(d for d in VIDEO_FRAMES.iterdir() if (d / "clouds").is_dir()):
            for f in sorted((clip / "clouds").glob("cloud_*.ply"))[:20]:
                out.append((f"video:{clip.name}/{f.name}", f"camera {clip.name} · {f.stem}"))
    return out


def _flat(a: np.ndarray, digits: int = 2) -> list:
    return np.round(a.astype(np.float64), digits).reshape(-1).tolist()


def level_ground(points: np.ndarray) -> np.ndarray:
    """Shift z so the ground near the sensor sits at 0 (uploads come in many conventions)."""
    from .pandaset import ground_offset

    out = points.astype(np.float32).copy()
    out[:, 2] -= ground_offset(out)
    return out


def make_data(points: np.ndarray, intensity: np.ndarray, source: str) -> tuple[dict, P.PipelineResult]:
    res = P.run(points)
    data = {
        "source": source,
        "raw": {"xyz": _flat(points), "intensity": _flat(intensity, 2)},
        "voxels": _flat(res.voxels),
        "ground": res.ground_mask.astype(int).tolist(),
        "objects": _flat(res.objects),
        "clusters": res.cluster_ids.tolist(),
        "boxes": res.boxes,
        "stages": [
            {"name": s.name, "ms": round(s.ms, 2), "in": s.points_in, "out": s.points_out,
             "hw": P.HW_FIT[s.name][0], "why": P.HW_FIT[s.name][1]}
            for s in res.stages
        ],
    }
    return data, res


def scenario_cloud(name: str) -> tuple[np.ndarray, np.ndarray, str]:
    if name in SCENARIOS:
        label, kw = SCENARIOS[name]
        scan = generate_scan(**kw)
        return scan.points, scan.intensity, label
    if name.startswith("sample:"):
        fname = Path(name[len("sample:"):]).name  # no path traversal
        path = SAMPLES / fname
        if path.suffix.lower() in SAMPLE_FORMATS and path.is_file():
            pts, inten = cloudio.read_file(path)
            return pts, inten, f"Recorded-format file samples/{fname}"
    if name.startswith("video:"):
        clip, _, fname = name[len("video:"):].partition("/")
        path = VIDEO_FRAMES / Path(clip).name / "clouds" / Path(fname).name  # no path traversal
        if path.suffix == ".ply" and path.is_file():
            pts, inten = cloudio.read_file(path)
            return pts, inten, f"Camera pseudo-lidar {Path(clip).name}/{path.stem}"
    raise KeyError(name)


def stage_table(res: P.PipelineResult) -> str:
    rows = ["| Stage | ms | Points in | Points out | Best-fit hardware class |", "|---|---:|---:|---:|---|"]
    for s in res.stages:
        rows.append(f"| {s.name} | {s.ms:.1f} | {s.points_in:,} | {s.points_out:,} | {P.HW_FIT[s.name][0]} |")
    total = sum(s.ms for s in res.stages)
    rows.append(f"| **total** | **{total:.1f}** | | | |")
    return "\n".join(rows)


def build(scenario: str = "street", file: str | None = None, pandaset: str | None = None,
          frame: int = 0, sensor: int = 1, level: bool = True) -> dict:
    if pandaset:
        from .pandaset import load_frame

        points, intensity = load_frame(pandaset, frame, sensor)
        source = f"PandaSet {Path(pandaset).name} frame {frame}"
    elif file:
        points, intensity = cloudio.read_file(file)
        if level:
            points = level_ground(points)
        source = f"File {Path(file).name}"
    else:
        points, intensity, source = scenario_cloud(scenario)
    data, res = make_data(points, intensity, source)
    VIEWER.mkdir(exist_ok=True)
    (VIEWER / "data.json").write_text(json.dumps(data, separators=(",", ":")))
    print(stage_table(res))
    print(f"\n{source} · {len(res.boxes)} boxes · wrote {VIEWER / 'data.json'}")
    return data


def write_samples() -> list[Path]:
    """Synthetic street saved in each recorded-file format, to test the upload path end to end."""
    SAMPLES.mkdir(exist_ok=True)
    scan = generate_scan(seed=7)
    # Recorded files usually have the sensor at z=0, so ground sits below it; store it that way.
    pts = scan.points - np.array([0, 0, 1.8], dtype=np.float32)
    out = []
    for ext in SAMPLE_FORMATS:
        path = SAMPLES / f"street{ext}"
        cloudio.write_file(path, pts, scan.intensity)
        out.append(path)
    return out


class Handler(http.server.SimpleHTTPRequestHandler):
    allowed_hosts: set[str] = set()

    def log_message(self, fmt, *args):  # quieter log
        if not self.path.startswith("/api/") or "error" in fmt:
            super().log_message(fmt, *args)

    def _host_ok(self) -> bool:
        # Refuse other Host headers so a web page can't reach this server via DNS rebinding.
        return self.headers.get("Host", "") in self.allowed_hosts

    def _json(self, code: int, obj) -> None:
        body = json.dumps(obj, separators=(",", ":")).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def end_headers(self):
        if not self.path.startswith("/api/"):
            self.send_header("Cache-Control", "no-cache")
        super().end_headers()

    def do_GET(self):
        if not self._host_ok():
            return self._json(403, {"error": "forbidden host"})
        url = urlparse(self.path)
        if url.path == "/api/scenarios":
            samples = sorted(p.name for p in SAMPLES.glob("*") if p.suffix.lower() in SAMPLE_FORMATS) if SAMPLES.is_dir() else []
            return self._json(200, {
                "scenarios": [{"id": k, "label": v[0]} for k, v in SCENARIOS.items()],
                "samples": [{"id": f"sample:{n}", "label": f"samples/{n}"} for n in samples],
                "video": [{"id": i, "label": lab} for i, lab in video_clouds()],
                "upload_types": list(cloudio.EXTENSIONS),
            })
        if url.path == "/api/run":
            name = parse_qs(url.query).get("scenario", ["street"])[0]
            try:
                pts, inten, source = scenario_cloud(name)
                if name.startswith("sample:"):
                    pts = level_ground(pts)
            except KeyError:
                return self._json(404, {"error": f"unknown scenario {name}"})
            except cloudio.CloudFormatError as e:
                return self._json(400, {"error": str(e)})
            return self._json(200, make_data(pts, inten, source)[0])
        if url.path.startswith("/api/"):
            return self._json(404, {"error": "not found"})
        return super().do_GET()

    def do_POST(self):
        if not self._host_ok():
            return self._json(403, {"error": "forbidden host"})
        url = urlparse(self.path)
        if url.path != "/api/upload":
            return self._json(404, {"error": "not found"})
        q = parse_qs(url.query)
        name = Path(q.get("name", ["upload.bin"])[0]).name
        level = q.get("level", ["1"])[0] == "1"
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            length = 0
        if length <= 0:
            return self._json(400, {"error": "empty upload"})
        if length > MAX_UPLOAD:
            return self._json(413, {"error": f"file is over {MAX_UPLOAD // 2**20} MB"})
        body = self.rfile.read(length)
        try:
            pts, inten = cloudio.read_bytes(body, name)
        except cloudio.CloudFormatError as e:
            return self._json(400, {"error": str(e)})
        if level:
            pts = level_ground(pts)
        return self._json(200, make_data(pts, inten, f"Uploaded {name}")[0])


def make_server(port: int) -> http.server.ThreadingHTTPServer:
    handler = functools.partial(Handler, directory=str(VIEWER))
    Handler.allowed_hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}
    return http.server.ThreadingHTTPServer(("127.0.0.1", port), handler)


def serve(port: int) -> None:
    with make_server(port) as httpd:
        print(f"lidar-prep viewer on http://127.0.0.1:{port}/")
        httpd.serve_forever()


def main() -> None:
    ap = argparse.ArgumentParser(prog="lidar-prep")
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--scenario", default="street", choices=list(SCENARIOS))
    b.add_argument("--file", help="point cloud file (.pcd .ply .bin .xyz .txt .csv .npy)")
    b.add_argument("--no-level", action="store_true", help="don't shift a --file cloud so ground is z=0")
    b.add_argument("--pandaset", help="PandaSet sequence folder (contains lidar/)")
    b.add_argument("--frame", type=int, default=0)
    b.add_argument("--sensor", type=int, default=1, choices=[-1, 0, 1])
    e = sub.add_parser("export")
    e.add_argument("path")
    e.add_argument("--scenario", default="street", choices=list(SCENARIOS))
    sub.add_parser("samples")
    tv = sub.add_parser("test-video")
    tv.add_argument("--out", default="video/test")
    tv.add_argument("--seconds", type=float, default=5.0)
    fr = sub.add_parser("frames")
    fr.add_argument("video")
    fr.add_argument("--fps", type=float, default=2.0)
    fr.add_argument("--out", default=None, help="default: video/frames/<video name>")
    fr.add_argument("--max", type=int, default=None)
    dp = sub.add_parser("depth")
    dp.add_argument("frames_dir")
    dp.add_argument("--gt", help="test clip folder with depth_NNNN.npy + camera.json, to score the model")
    dp.add_argument("--size", type=int, default=518, help="model input short side (multiple of 14)")
    dp.add_argument("--provider", choices=["cpu", "coreml"], default="cpu")
    dp.add_argument("--out", default=None)
    lf = sub.add_parser("lift")
    lf.add_argument("frames_dir")
    lf.add_argument("--camera", help="camera.json with hfov_deg and height_m")
    lf.add_argument("--hfov", type=float, help="horizontal field of view, degrees")
    lf.add_argument("--height", type=float, help="camera height above the road, metres")
    lf.add_argument("--gt", help="test clip folder, to score metric depth")
    lf.add_argument("--max-range", type=float, default=80.0)
    lf.add_argument("--out", default=None)
    s = sub.add_parser("serve")
    s.add_argument("--port", type=int, default=4180)
    args = ap.parse_args()
    if args.cmd == "build":
        build(args.scenario, args.file, args.pandaset, args.frame, args.sensor, not args.no_level)
    elif args.cmd == "export":
        pts, inten, _ = scenario_cloud(args.scenario)
        cloudio.write_file(args.path, pts, inten)
        print(f"wrote {len(pts):,} points to {args.path}")
    elif args.cmd == "samples":
        for p in write_samples():
            print(f"wrote {p.relative_to(ROOT)} ({p.stat().st_size / 1e6:.1f} MB)")
    elif args.cmd == "test-video":
        from .video import render_test_video

        cam = render_test_video(args.out, seconds=args.seconds)
        print(f"wrote {args.out}/dashcam.mp4: {cam['frames']} frames, {cam['width']}x{cam['height']} @ {cam['fps']} fps, "
              f"plus depth_NNNN.npy and camera.json")
    elif args.cmd == "frames":
        from .video import extract_frames

        out = args.out or str(ROOT / "video" / "frames" / Path(args.video).stem)
        info = extract_frames(args.video, out, args.fps, args.max)
        print(f"wrote {len(info['frames'])} frames from {info['video']} ({info['width']}x{info['height']}, "
              f"source {info['source_fps']:.2f} fps) to {out}")
    elif args.cmd == "depth":
        from .depth import run

        r = run(args.frames_dir, args.out, args.gt, args.size, args.provider)
        sm = r["summary"]
        print(f"{sm['frames']} frames · {sm['ms_per_frame_median']} ms/frame (first {sm['ms_first_frame']} ms) · {sm['provider']}")
        if "abs_rel_mean" in sm:
            print(f"vs true depth (<= 80 m, scale+offset aligned): AbsRel {sm['abs_rel_mean']:.3f} · "
                  f"δ<1.25 {100 * sm['delta1_mean']:.1f}% · RMSE {sm['rmse_m_mean']:.2f} m")
            bands = [k for k in sm if k.startswith("abs_rel_") and k.endswith("m_mean")]
            print("AbsRel by distance: " + " · ".join(f"{k[8:-5].replace('_', '-')}: {sm[k]:.3f}" for k in bands if sm[k] is not None))
        print(f"wrote {r['out']}")
    elif args.cmd == "lift":
        from .lift import run as lift_run

        r = lift_run(args.frames_dir, None, args.out, args.camera, args.hfov, args.height, args.gt, args.max_range)
        sm = r["summary"]
        print(f"{sm['frames']} clouds · ~{sm['points_per_frame_median']:,} points each · scale from {sm['scale_from']}")
        if "abs_rel_mean" in sm:
            print(f"metric depth vs truth (no alignment): AbsRel {sm['abs_rel_mean']:.3f} · "
                  f"δ<1.25 {100 * sm['delta1_mean']:.1f}% · RMSE {sm['rmse_m_mean']:.2f} m · sky kept {100 * sm['sky_kept_as_points_mean']:.1f}%")
            bands = [k for k in sm if k.startswith("abs_rel_") and k.endswith("m_mean")]
            print("AbsRel by distance: " + " · ".join(f"{k[8:-5].replace('_', '-')}: {sm[k]:.3f}" for k in bands if sm[k] is not None))
        print(f"wrote {r['out']}")
    else:
        serve(args.port)
