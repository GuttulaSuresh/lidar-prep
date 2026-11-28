"""Fit a music track to the video's story arc, then line its beats up with the scene cuts.

    python scripts/fit_music.py TRACK.wav [TRACK2.wav ...]

The edit has a shape: a quiet hook, a calm setup, rising tension while the camera fails,
a peak at the FPGA reveal, and a settle at the end. For each track we:

1. measure loudness per 0.5 s (RMS, dB),
2. slide a window the length of the video along the track and keep the start time whose
   loudness curve correlates best with that target arc,
3. nudge that start by up to half a beat so musical onsets land on the scene cuts.

Prints a ranked table and writes music_fit.json (start time per track) next to this script's
video folder. This is a measurement of loudness and onsets, not of mood: a person still has
to listen and choose.
"""

import json
import sys
import wave
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "video" / "article" / "music_fit.json"

# Scene timeline of the edit (start, length, target intensity 0..1). Keep in sync with
# make_article_video.py: 7 scenes, 0.6 s crossfades.
XFADE = 0.6
SCENES = [("hook: real lidar cloud", 7.0, 0.45), ("camera vs lidar split", 8.4, 0.40), ("roof lidar", 6.6, 0.50),
          ("camera guesses depth", 9.0, 0.65), ("detector: 9 vs 5", 9.2, 0.85), ("FPGA reveal", 8.0, 1.00),
          ("end card", 6.0, 0.35)]
STEP = 0.5


def timeline():
    starts, t = [], 0.0
    for _, d, _ in SCENES:
        starts.append(t)
        t += d - XFADE
    total = starts[-1] + SCENES[-1][1]
    return starts, total


def target_curve(total):
    starts, _ = timeline()
    ts = np.arange(0, total, STEP)
    tgt = np.zeros_like(ts)
    for (_, d, level), st in zip(SCENES, starts):
        tgt[(ts >= st) & (ts < st + d)] = level
    tgt[ts >= total - 3] *= np.linspace(1, 0.4, int((ts >= total - 3).sum()))  # fade-out region
    return tgt


def load(path):
    w = wave.open(str(path))
    sr, n, ch, sw = w.getframerate(), w.getnframes(), w.getnchannels(), w.getsampwidth()
    x = np.frombuffer(w.readframes(n), dtype={2: np.int16, 4: np.int32}[sw]).astype(np.float32)
    return x.reshape(-1, ch).mean(1) / float(2 ** (8 * sw - 1)), sr


def fit(path):
    x, sr = load(path)
    hop = int(sr * STEP)
    rms = np.array([np.sqrt(np.mean(x[i:i + hop] ** 2)) for i in range(0, len(x) - hop, hop)])
    db = 20 * np.log10(rms + 1e-9)
    starts, total = timeline()
    tgt = target_curve(total)
    m = len(tgt)
    best = (-2.0, 0)
    for k in range(0, len(db) - m):
        seg = db[k:k + m]
        if seg[:4].mean() < db.max() - 30:  # don't start in silence
            continue
        c = np.corrcoef(seg, tgt)[0, 1]
        if c > best[0]:
            best = (c, k)
    corr, k = best
    start = k * STEP

    # Beat alignment: onset strength envelope at 10 ms resolution.
    h = int(sr * 0.01)
    env = np.array([np.sqrt(np.mean(x[i:i + h] ** 2)) for i in range(0, len(x) - h, h)])
    onset = np.maximum(np.diff(env, prepend=env[0]), 0)
    ac = np.correlate(onset - onset.mean(), onset - onset.mean(), "full")[len(onset) - 1:]
    lag = np.arange(len(ac)) * 0.01
    sel = (lag > 0.33) & (lag < 1.0)
    beat = float(lag[sel][ac[sel].argmax()])
    cuts = np.array(starts[1:]) + XFADE / 2  # middle of each crossfade
    best_shift, best_score = 0.0, -1.0
    for shift in np.arange(-beat / 2, beat / 2, 0.01):
        idx = ((start + shift + cuts) / 0.01).astype(int)
        if idx.min() < 0 or idx.max() + 3 >= len(onset):
            continue
        score = sum(onset[i - 3:i + 4].max() for i in idx)
        if score > best_score:
            best_shift, best_score = float(shift), float(score)
    start = max(0.0, start + best_shift)
    peak_at = float(np.argmax(db[int(start / STEP):int(start / STEP) + m]) * STEP)
    return {"track": path.stem, "start_s": round(start, 2), "fit": round(float(corr), 3), "bpm": round(60 / beat),
            "loudest_at_s": peak_at, "video_s": round(total, 2)}


def main():
    rows = sorted((fit(Path(p)) for p in sys.argv[1:]), key=lambda r: -r["fit"])
    print(f"{'track':24s} {'fit':>6s} {'start':>7s} {'bpm':>4s}  loudest at (video s)")
    for r in rows:
        print(f"{r['track']:24s} {r['fit']:6.3f} {r['start_s']:6.1f}s {r['bpm']:4d}  {r['loudest_at_s']:.1f}")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(rows, indent=1))
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
