"""Article lead image: the dashcam frame next to the camera's depth estimate, 1920x1080.

    uv run --all-extras python scripts/make_lead_image.py [OUT.png]

Renders the test street at 1280x720 (sharper than the 640x360 clip), runs Depth Anything
V2 Small on it, scores it against the true depth, and lays both out with the measured
error by distance. The error bars come from the 10-frame clip run (`lidar-prep lift ... --gt`,
clouds.json), the same numbers the article quotes; the panels show the scene at higher
resolution for readability.
"""

import json

import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from lidar_prep import depth as D  # noqa: E402
from lidar_prep import video as V  # noqa: E402
from lidar_prep.scene import default_boxes  # noqa: E402

W, H = 1920, 1080
BG, INK, DIM, ACCENT = (11, 15, 20), (230, 237, 243), (139, 152, 165), (255, 176, 46)
FONT = "/System/Library/Fonts/HelveticaNeue.ttc"


def font(size, bold=False):
    try:
        return ImageFont.truetype(FONT, size, index=1 if bold else 0)
    except OSError:
        return ImageFont.load_default()


def main(out: Path) -> None:
    w, h, hfov, cam_h = 1280, 720, 90.0, 1.5  # same camera as the clip, sharper
    rays, _ = V.camera_rays(w, h, hfov)
    bgr, _ = V.render_frame(default_boxes(np.random.default_rng(7)), np.array([0.0, -1.6, cam_h]), rays, w, h,
                                np.random.default_rng(0))
    rel = D.DepthModel(size=518).predict(bgr)

    clip = ROOT / "video" / "frames" / "dashcam" / "clouds" / "clouds.json"
    if not clip.is_file():
        raise SystemExit("run the video steps first (frames, depth, lift --gt) so the error bars match the article")
    sc = {k[:-5]: v for k, v in json.loads(clip.read_text())["summary"].items() if k.endswith("_mean")}

    left = Image.fromarray(bgr[:, :, ::-1])
    right = Image.fromarray(D.preview(rel)[:, :, ::-1])
    pw, ph = 900, 506
    left, right = left.resize((pw, ph), Image.LANCZOS), right.resize((pw, ph), Image.LANCZOS)

    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    d.text((60, 52), "What a camera sees vs. what it can measure", font=font(56, True), fill=INK)
    d.text((60, 128), "One dashcam frame, and the distance an open depth model estimates for every pixel",
           font=font(30), fill=DIM)

    y0, gap = 210, 1920 - 60 * 2 - pw * 2
    for i, (panel, label) in enumerate(((left, "Camera frame"), (right, "Estimated depth  (bright = near, dark = far)"))):
        x = 60 + i * (pw + gap)
        img.paste(panel, (x, y0))
        d.rectangle([x - 1, y0 - 1, x + pw, y0 + ph], outline=(36, 48, 64), width=2)
        d.text((x, y0 + ph + 16), label, font=font(28, True), fill=INK)

    # Error by distance, as a bar row.
    bands = [("0–10 m", sc["abs_rel_0_10m"]), ("10–20 m", sc["abs_rel_10_20m"]),
             ("20–40 m", sc["abs_rel_20_40m"]), ("40–80 m", sc["abs_rel_40_80m"])]
    by = 820
    d.text((60, by), "Depth error by distance (vs. true depth, averaged over a 10-frame clip)", font=font(30, True), fill=INK)
    bw = (W - 120 - 3 * 30) // 4
    top = max(v for _, v in bands)
    for k, (name, v) in enumerate(bands):
        x = 60 + k * (bw + 30)
        d.text((x, by + 54), name, font=font(28), fill=DIM)
        pct = f"{100 * v:.0f}%"
        d.text((x + bw - d.textlength(pct, font=font(34, True)), by + 48), pct, font=font(34, True), fill=ACCENT)
        d.rounded_rectangle([x, by + 104, x + bw, by + 122], radius=9, fill=(42, 55, 70))
        d.rounded_rectangle([x, by + 104, x + max(18, int(bw * v / top)), by + 122], radius=9, fill=ACCENT)
    d.text((60, H - 62), "Synthetic street · Depth Anything V2 Small (open source) · distance scale set from camera height alone; true depth used only to score it",
           font=font(24), fill=DIM)

    out.parent.mkdir(parents=True, exist_ok=True)
    img.save(out, optimize=True)
    print(f"wrote {out} · bands " + ", ".join(f"{n} {100 * v:.1f}%" for n, v in bands))


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else Path.home() / "Documents" / "LinkedIn - Sensor to Silicon - lead image.png")
