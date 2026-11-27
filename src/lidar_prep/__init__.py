"""lidar-prep: a small lidar point-cloud preprocessing demo.

    lidar-prep build [--seed N]   generate a scan, run the pipeline, write viewer/data.json
    lidar-prep build --pandaset DIR [--frame N] [--sensor 0|1|-1]
                                  same, on one frame of a PandaSet sequence
    lidar-prep serve [--port P]   serve the viewer on http://127.0.0.1:P (default 4180)
"""

import argparse
import functools
import http.server
import json
from pathlib import Path

import numpy as np

from . import pipeline as P
from .scene import generate_scan

ROOT = Path(__file__).resolve().parents[2]
VIEWER = ROOT / "viewer"


def _flat(a: np.ndarray, digits: int = 2) -> list:
    return np.round(a.astype(np.float64), digits).reshape(-1).tolist()


def stage_table(res: P.PipelineResult) -> str:
    rows = ["| Stage | ms | Points in | Points out | Best-fit hardware class |", "|---|---:|---:|---:|---|"]
    for s in res.stages:
        rows.append(f"| {s.name} | {s.ms:.1f} | {s.points_in:,} | {s.points_out:,} | {P.HW_FIT[s.name][0]} |")
    total = sum(s.ms for s in res.stages)
    rows.append(f"| **total** | **{total:.1f}** | | | |")
    return "\n".join(rows)


def build(seed: int, pandaset: str | None = None, frame: int = 0, sensor: int = 1) -> dict:
    if pandaset:
        from .pandaset import load_frame

        points, intensity = load_frame(pandaset, frame, sensor)
        source = f"PandaSet {Path(pandaset).name} frame {frame}"
    else:
        scan = generate_scan(seed=seed)
        points, intensity = scan.points, scan.intensity
        source = f"synthetic seed {seed}"
    res = P.run(points)
    data = {
        "seed": seed,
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
    VIEWER.mkdir(exist_ok=True)
    (VIEWER / "data.json").write_text(json.dumps(data, separators=(",", ":")))
    print(stage_table(res))
    print(f"\n{source} · {len(res.boxes)} boxes · wrote {VIEWER / 'data.json'}")
    return data


def serve(port: int) -> None:
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(VIEWER))
    with http.server.ThreadingHTTPServer(("127.0.0.1", port), handler) as httpd:
        print(f"lidar-prep viewer on http://127.0.0.1:{port}/")
        httpd.serve_forever()


def main() -> None:
    ap = argparse.ArgumentParser(prog="lidar-prep")
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--seed", type=int, default=7)
    b.add_argument("--pandaset", help="PandaSet sequence folder (contains lidar/)")
    b.add_argument("--frame", type=int, default=0)
    b.add_argument("--sensor", type=int, default=1, choices=[-1, 0, 1])
    s = sub.add_parser("serve")
    s.add_argument("--port", type=int, default=4180)
    args = ap.parse_args()
    if args.cmd == "build":
        build(args.seed, args.pandaset, args.frame, args.sensor)
    else:
        serve(args.port)
