"""Render the article video's frames: 60 s, 1080x1350 (4:5 portrait), 30 fps, JPEG sequence.

    uv run --all-extras python scripts/make_article_video.py

Frames go to video/article/frames/. Encoding, music and checks are done afterwards with
the ffmpeg skill (sequence.py, audio.py, check.py). Every number on screen comes from this
project's own runs (README / clouds.json / viewer/hw.json); photos are Wikimedia Commons,
credited in video/article/assets/credits.txt.
"""

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from lidar_prep import cloudio  # noqa: E402
from lidar_prep import depth as D  # noqa: E402
from lidar_prep import pipeline as P  # noqa: E402
from lidar_prep import video as V  # noqa: E402
from lidar_prep.scene import default_boxes, generate_scan  # noqa: E402

W, H, FPS = 1080, 1350, 30
ART = ROOT / "video" / "article"
ASSETS, FRAMES = ART / "assets", ART / "frames"
FONT = "/System/Library/Fonts/HelveticaNeue.ttc"
INK, DIM, ACCENT, BG = (240, 244, 248), (170, 182, 195), (255, 176, 46), (11, 15, 20)
XFADE = 0.6  # seconds of crossfade between scenes


def font(size, bold=False):
    return ImageFont.truetype(FONT, size, index=1 if bold else 0)


def ease(x):
    x = min(max(x, 0.0), 1.0)
    return x * x * (3 - 2 * x)


def fade_in(t, start, dur=0.6):
    return ease((t - start) / dur)


# ---------- text ----------
def draw_text(img, lines, y, t, start, size=62, sub=None, sub_size=36, align="center"):
    """Bold headline lines (+ optional dim subline) fading/rising in at `start`, with a soft shadow."""
    a = fade_in(t, start)
    if a <= 0:
        return
    rise = int(18 * (1 - a))
    layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    f, fs = font(size, True), font(sub_size)
    rows = [(ln, f, INK) for ln in lines] + ([(sub, fs, DIM)] if sub else [])
    yy = y + rise
    for text, fnt, col in rows:
        tw = d.textlength(text, font=fnt)
        x = (W - tw) / 2 if align == "center" else 70
        for dx, dy in ((0, 3), (2, 2)):
            d.text((x + dx, yy + dy), text, font=fnt, fill=(0, 0, 0, int(170 * a)))
        d.text((x, yy), text, font=fnt, fill=col + (int(255 * a),))
        yy += int(fnt.size * 1.22) + (10 if fnt is fs else 0)
    img.alpha_composite(layer)


def scrim(img, y0, y1, strength=200):
    """Dark gradient band so text stays readable over photos."""
    g = np.zeros((H, 1), np.float32)
    mid = np.clip((np.arange(H) - y0) / max(1, (y1 - y0)), 0, 1)
    g[:, 0] = np.where((np.arange(H) >= y0) & (np.arange(H) <= y1), np.sin(mid * np.pi) ** 0.6, 0)
    alpha = (g * strength).astype(np.uint8)
    over = Image.new("RGBA", img.size, (0, 0, 0, 0))
    over.putalpha(Image.fromarray(np.repeat(alpha, W, axis=1)))
    img.alpha_composite(over)


def credit(img, text):
    d = ImageDraw.Draw(img)
    f = font(20)
    d.text((W - 30 - d.textlength(text, font=f), H - 40), text, font=f, fill=(200, 205, 210, 170))


# ---------- photo with slow zoom ----------
class Photo:
    def __init__(self, path, focus=(0.5, 0.5), zoom=(1.0, 1.12), crop_box=None):
        im = Image.open(path).convert("RGB")
        if crop_box:
            w, h = im.size
            im = im.crop((int(crop_box[0] * w), int(crop_box[1] * h), int(crop_box[2] * w), int(crop_box[3] * h)))
        # Cover-fit at 1.25x so we can zoom without upscaling much.
        s = max(W * 1.25 / im.width, H * 1.25 / im.height)
        self.im = im.resize((int(im.width * s), int(im.height * s)), Image.LANCZOS)
        self.focus, self.zoom = focus, zoom

    def frame(self, u):
        z = self.zoom[0] + (self.zoom[1] - self.zoom[0]) * ease(u)
        cw = min(1.25 * W / z, self.im.width)  # crop window in the pre-scaled image
        ch = min(cw * H / W, self.im.height)
        cw = ch * W / H
        cx, cy = self.focus[0] * self.im.width, self.focus[1] * self.im.height
        x0 = max(0.0, min(cx - cw / 2, self.im.width - cw))
        y0 = max(0.0, min(cy - ch / 2, self.im.height - ch))
        return self.im.resize((W, H), Image.BILINEAR, box=(x0, y0, x0 + cw, y0 + ch)).convert("RGBA")


class FramedPhoto:
    """Landscape image shown whole, over a blurred, darkened full-bleed copy of itself."""

    def __init__(self, path, top=330, width=W - 80):
        im = Image.open(path).convert("RGB")
        s = width / im.width
        self.card = im.resize((width, int(im.height * s)), Image.LANCZOS)
        bg = im.resize((int(im.width * H / im.height), H), Image.BILINEAR) if im.width / im.height < W / H else \
            im.resize((W * 2, int(im.height * W * 2 / im.width)), Image.BILINEAR)
        bg = bg.crop(((bg.width - W) // 2, (bg.height - H) // 2, (bg.width - W) // 2 + W, (bg.height - H) // 2 + H))
        bg = bg.filter(ImageFilter.GaussianBlur(28))
        self.bg = Image.blend(bg, Image.new("RGB", (W, H), BG), 0.55)
        self.top = top

    def frame(self, u):
        img = self.bg.copy().convert("RGBA")
        z = 1.0 + 0.05 * ease(u)
        card = self.card.resize((int(self.card.width * z), int(self.card.height * z)), Image.BILINEAR)
        img.paste(card, ((W - card.width) // 2, self.top - (card.height - self.card.height) // 2))
        return img


# ---------- point-cloud renderer ----------
def look_at(eye, target):
    f = target - eye
    f /= np.linalg.norm(f)
    r = np.cross(f, [0, 0, 1.0])
    r /= np.linalg.norm(r)
    u = np.cross(r, f)
    return np.stack([r, u, f])


def render_cloud(pts, cols, eye, target, w, h, fov_deg=55, boxes=(), box_cols=(), point_scale=90):
    R = look_at(np.array(eye, float), np.array(target, float))
    cam = (pts - eye) @ R.T
    keep = cam[:, 2] > 0.5
    cam, c = cam[keep], cols[keep]
    f = (w / 2) / np.tan(np.radians(fov_deg) / 2)
    u = (cam[:, 0] * f / cam[:, 2] + w / 2).astype(int)
    v = (-cam[:, 1] * f / cam[:, 2] + h / 2).astype(int)
    order = np.argsort(-cam[:, 2])  # far first, near overwrites
    u, v, c = u[order], v[order], c[order]
    img = np.zeros((h, w, 3), np.uint8)
    img[:] = (8, 11, 16)
    size = np.clip((point_scale / cam[order, 2]).astype(int), 1, 3)
    for s in (1, 2, 3):
        m = size >= s
        for dx in range(s):
            for dy in range(s):
                uu, vv = u[m] + dx, v[m] + dy
                ok = (uu >= 0) & (uu < w) & (vv >= 0) & (vv < h)
                img[vv[ok], uu[ok]] = c[m][ok]
    pil = Image.fromarray(img).convert("RGBA")
    d = ImageDraw.Draw(pil)
    for b, col in zip(boxes, box_cols):
        lo, hi = np.array(b["lo"]), np.array(b["hi"])
        corners = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
        cc = (corners - eye) @ R.T
        if (cc[:, 2] <= 0.5).any():
            continue
        p2 = np.stack([cc[:, 0] * f / cc[:, 2] + w / 2, -cc[:, 1] * f / cc[:, 2] + h / 2], 1)
        for a, z in ((0, 1), (0, 2), (0, 4), (1, 3), (1, 5), (2, 3), (2, 6), (3, 7), (4, 5), (4, 6), (5, 7), (6, 7)):
            d.line([tuple(p2[a]), tuple(p2[z])], fill=col, width=2)
    return pil


def height_colours(pts):
    t = np.clip(pts[:, 2] / 4.0, 0, 1)[:, None]
    lo, hi = np.array([40, 90, 200]), np.array([255, 170, 60])
    return (lo * (1 - t) + hi * t).astype(np.uint8)


# ---------- scene assets ----------
def drive_x(i):
    return i * 1.2 / FPS  # 1.2 m/s: about 10 m in 8.4 s, well short of the car parked at 21.8 m


class Drive:
    """Synthetic dashcam drive at 30 fps; each frame ray-cast on first use and cached as JPEG."""

    def __init__(self, n, w=1080, h=608):
        self.n, self.w, self.h = n, w, h
        self.cache = ART / "drive"
        self.cache.mkdir(parents=True, exist_ok=True)
        self.rays = None

    def get(self, i):
        i = min(max(i, 0), self.n - 1)
        f = self.cache / f"drive_{i:04d}.jpg"
        if not f.is_file():
            if self.rays is None:
                self.rays, _ = V.camera_rays(self.w, self.h, 90.0)
                self.boxes = default_boxes(np.random.default_rng(7))
            img, _ = V.render_frame(self.boxes, np.array([drive_x(i), -1.6, 1.5]), self.rays, self.w, self.h,
                                    np.random.default_rng(i))
            Image.fromarray(img[:, :, ::-1]).save(f, quality=92)
        return Image.open(f).convert("RGBA")


def depth_pair(w=1080, h=608):
    cache = ART / "depth_pair.npz"
    if cache.is_file():
        z = np.load(cache)
        return z["rgb"], z["dep"]
    rays, _ = V.camera_rays(w, h, 90.0)
    bgr, _ = V.render_frame(default_boxes(np.random.default_rng(7)), np.array([0.0, -1.6, 1.5]), rays, w, h,
                            np.random.default_rng(0))
    rel = D.DepthModel(size=518).predict(bgr)
    rgb, dep = bgr[:, :, ::-1], D.preview(rel)[:, :, ::-1]
    np.savez(cache, rgb=rgb, dep=dep)
    return rgb, dep


def main():
    FRAMES.mkdir(parents=True, exist_ok=True)
    for old in FRAMES.glob("*.jpg"):
        old.unlink()

    hw = json.loads((ROOT / "viewer" / "hw.json").read_text())
    clip = json.loads((ROOT / "video" / "frames" / "dashcam" / "clouds" / "clouds.json").read_text())["summary"]
    bands = [clip["abs_rel_0_10m_mean"], clip["abs_rel_10_20m_mean"], clip["abs_rel_20_40m_mean"], clip["abs_rel_40_80m_mean"]]

    roof = Photo(ASSETS / "roof.jpg", focus=(0.48, 0.6), zoom=(1.0, 1.12), crop_box=(0.1, 0.0, 1.0, 0.75))
    real_cloud = Photo(ASSETS / "cloud.jpg", focus=(0.5, 0.5), zoom=(1.0, 1.18))
    fpga = FramedPhoto(ASSETS / "fpga.jpg", top=330)
    drive = Drive(int(8.4 * FPS))
    rgb, dep = depth_pair()

    scan = generate_scan()
    lidar_pts = scan.points
    lidar_boxes = P.run(lidar_pts).boxes
    cam_pts, _ = cloudio.read_file(ROOT / "video" / "frames" / "dashcam" / "clouds" / "cloud_0000.ply")
    cam_boxes = P.run(cam_pts).boxes
    cam_pts = cam_pts + np.array([0, -1.6, 0], np.float32)  # camera sat 1.6 m right of the lidar
    for b in cam_boxes:
        b["lo"][1] -= 1.6
        b["hi"][1] -= 1.6
    lidar_cols, cam_cols = height_colours(lidar_pts), height_colours(cam_pts)

    eye_y, eye_z = -1.6, 1.5

    def lidar_view(i):
        """The lidar scan seen from the dashcam's pose, coloured by distance (warm = near)."""
        x = drive_x(i)
        eye = np.array([x, eye_y, eye_z])
        dist = np.linalg.norm(lidar_pts - eye, axis=1)
        tcol = np.clip(dist / 45.0, 0, 1)[:, None]
        cols = (np.array([255, 190, 70]) * (1 - tcol) + np.array([60, 110, 255]) * tcol).astype(np.uint8)
        return render_cloud(lidar_pts, cols, eye, eye + np.array([10.0, 0, -0.2]), 1080, 608, fov_deg=90, point_scale=170)

    def s_split(t, u):
        img = Image.new("RGBA", (W, H), BG + (255,))
        i = int(u * (drive.n - 1))
        cam = drive.get(i).crop((0, 44, 1080, 564))
        lid = lidar_view(i).crop((0, 44, 1080, 564))
        img.paste(cam, (0, 250))
        img.paste(lid, (0, 250 + 520 + 40))
        d = ImageDraw.Draw(img)
        for txt, y, col in (("WHAT THE CAMERA SEES", 268, INK), ("WHAT THE LIDAR MEASURES", 268 + 560, (255, 190, 70))):
            tw = d.textlength(txt, font=font(28, True))
            d.rounded_rectangle([24, y - 6, 48 + tw, y + 38], radius=8, fill=(8, 11, 16, 210))
            d.text((36, y), txt, font=font(28, True), fill=col + (255,))
        draw_text(img, ["Do self-driving cars need lidar?"], 70, t, 0.2, size=56)
        draw_text(img, [], 150, t, 1.2, sub="I built a test bench to measure it.", sub_size=38)
        return img

    def s_roof(t, u):
        img = roof.frame(u)
        scrim(img, 900, 1350, 230)
        draw_text(img, ["Lidar measures distance", "with light, point by point."], 1000, t, 0.4, size=58)
        credit(img, "Photo: Retired electrician, CC0")
        return img

    def s_real_cloud(t, u):
        img = real_cloud.frame(u)
        scrim(img, 0, 480, 235)
        draw_text(img, ["This is how a self-driving car", "sees a street."], 110, t, 0.4, size=58)
        draw_text(img, [], 262, t, 1.6, sub="A real 64-beam lidar, one laser point at a time.", sub_size=36)
        credit(img, "Point cloud: Daniel L. Lu, CC BY 4.0")
        return img

    def s_depth(t, u):
        img = Image.new("RGBA", (W, H), BG + (255,))
        a = Image.fromarray(rgb).convert("RGBA")
        b = Image.fromarray(dep).convert("RGBA")
        wipe = int(W * ease((t - 1.6) / 1.8))
        panel = a.copy()
        if wipe > 0:
            panel.paste(b.crop((0, 0, wipe, b.height)), (0, 0))
            ImageDraw.Draw(panel).line([(wipe, 0), (wipe, b.height)], fill=ACCENT + (255,), width=4)
        img.paste(panel, (0, 260))
        draw_text(img, ["A camera has to", "guess the distance."], 60, t, 0.3, size=60)
        # error bars
        d = ImageDraw.Draw(img)
        a2 = fade_in(t, 3.6)
        if a2 > 0:
            d.text((70, 925), "Camera depth error by distance", font=font(36, True), fill=INK + (int(255 * a2),))
            names = ["0–10 m", "10–20 m", "20–40 m", "40–80 m"]
            for k, (nm, v) in enumerate(zip(names, bands)):
                y = 990 + k * 78
                grow = ease((t - 3.8 - 0.25 * k) / 0.8)
                d.text((70, y), nm, font=font(32), fill=DIM + (int(255 * a2),))
                d.rounded_rectangle([260, y + 8, 900, y + 30], radius=11, fill=(42, 55, 70, int(255 * a2)))
                if grow > 0:
                    d.rounded_rectangle([260, y + 8, 260 + max(22, int(640 * v / max(bands) * grow)), y + 30], radius=11,
                                        fill=ACCENT + (int(255 * a2),))
                d.text((925, y - 2), f"{100 * v:.0f}%", font=font(36, True), fill=ACCENT + (int(255 * a2 * grow),))
        return img

    def s_clouds(t, u):
        img = Image.new("RGBA", (W, H), BG + (255,))
        yaw = np.radians(-150 + 40 * ease(u))
        target = np.array([22.0, 0.0, 0.0])
        eye = target + np.array([38 * np.cos(yaw), 38 * np.sin(yaw), 16.0])
        ph = 470
        lid = render_cloud(lidar_pts, lidar_cols, eye, target, W, ph, boxes=lidar_boxes,
                           box_cols=[(110, 220, 255, 255)] * len(lidar_boxes))
        cam = render_cloud(cam_pts, cam_cols, eye, target, W, ph, boxes=cam_boxes,
                           box_cols=[(255, 120, 160, 255)] * len(cam_boxes))
        img.paste(lid, (0, 200))
        img.paste(cam, (0, 200 + ph + 90))
        d = ImageDraw.Draw(img)
        for (txt, y, col) in (("LIDAR", 215, (110, 220, 255, 255)), ("CAMERA (PSEUDO-LIDAR)", 215 + ph + 90, (255, 120, 160, 255))):
            tw = d.textlength(txt, font=font(30, True))
            d.rounded_rectangle([28, y - 6, 52 + tw, y + 40], radius=8, fill=(8, 11, 16, 220))
            d.text((40, y), txt, font=font(30, True), fill=col)
        draw_text(img, ["Same street. Same detector."], 70, t, 0.2, size=56)
        a = fade_in(t, 2.4)
        if a > 0:
            d.text((40, 200 + ph + 22), "Found 9 of 11 road objects", font=font(40, True), fill=INK + (int(255 * a),))
        a = fade_in(t, 4.0)
        if a > 0:
            d.text((40, 200 + 2 * ph + 90 + 22), "Found 5 of 11  ·  none beyond 24 m", font=font(40, True),
                   fill=INK + (int(255 * a),))
        return img

    def s_fpga(t, u):
        img = fpga.frame(u)
        draw_text(img, ["Lidar's real challenge:", "72,000 points every frame."], 110, t, 0.3, size=58)
        mhz = hw["fmax_mhz"]
        draw_text(img, [f"On a small open FPGA:", f"{mhz:.0f} million points a second."], 960, t, 2.6, size=54)
        draw_text(img, [], 1120, t, 3.6, sub=f"Under 1 ms a frame, bit-exact with the software.", sub_size=36)
        credit(img, "Photo: Popolon, CC BY-SA 4.0")
        return img

    def s_end(t, u):
        img = Image.new("RGBA", (W, H), BG + (255,))
        draw_text(img, ["From the sensor", "to the silicon."], 470, t, 0.3, size=84)
        draw_text(img, [], 720, t, 1.2, sub="Open tools · open data · published papers", sub_size=38)
        a = fade_in(t, 2.0)
        if a > 0:
            d = ImageDraw.Draw(img)
            f = font(24)
            for k, line in enumerate(["Music: Kevin MacLeod (incompetech.com), CC BY 4.0",
                                      "Photos: Wikimedia Commons, credits in the post"]):
                d.text(((W - d.textlength(line, font=f)) / 2, 1180 + k * 38), line, font=f, fill=DIM + (int(220 * a),))
        return img

    scenes = [(s_real_cloud, 7.0), (s_split, 8.4), (s_roof, 6.6), (s_depth, 9.0),
              (s_clouds, 9.2), (s_fpga, 8.0), (s_end, 6.0)]
    total = sum(d for _, d in scenes) - XFADE * (len(scenes) - 1)
    n = int(round(total * FPS))
    starts, acc = [], 0.0
    for _, d in scenes:
        starts.append(acc)
        acc += d - XFADE
    if "--preview" in sys.argv:
        stills = [fn(d * 0.75, 0.75).convert("RGB").resize((W // 3, H // 3)) for (fn, d) in scenes]
        sheet = Image.new("RGB", (4 * W // 3, 2 * H // 3), BG)
        for k, im in enumerate(stills):
            sheet.paste(im, ((k % 4) * W // 3, (k // 4) * H // 3))
        out = ART / "preview.jpg"
        sheet.save(out, quality=85)
        print(f"wrote {out}")
        return
    print(f"rendering {n} frames ({total:.1f} s)")
    for i in range(n):
        tg = i / FPS
        layers = []
        for (fn, dur), st in zip(scenes, starts):
            if st - 1e-9 <= tg < st + dur:
                t = tg - st
                layers.append((fn(t, t / dur), st, dur))
        frame = layers[0][0]
        if len(layers) > 1:  # crossfade into the next scene
            nxt, st, _ = layers[1]
            alpha = ease((tg - st) / XFADE)
            frame = Image.blend(frame, nxt, alpha)
        frame.convert("RGB").save(FRAMES / f"frame_{i:04d}.jpg", quality=92)
        if i % 30 == 0:
            print(f"  {i}/{n}", end="\r")
    print(f"\nwrote {n} frames to {FRAMES}")


if __name__ == "__main__":
    main()
