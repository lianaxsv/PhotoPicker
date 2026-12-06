"""Generate PhotoPick's restaurant demo session: computer-rendered, not real photos.

Each scene is rendered procedurally in linear light (wood, marble, plates, pasta,
pizza, wine, candle, dessert, coffee, dining room) and then "photographed" with a
simple phone-camera model: exposure, hand-shake or focus blur, shot/read noise,
vignetting, lens haze, a tone curve, mild sharpening and JPEG compression. So an
underexposed shot is genuinely short on light and noisy, not just a dimmed copy.

Run: python scripts/generate_restaurant_demo.py [output_folder]
Default output: demo_photos/restaurant. Output is deterministic for a fixed
NumPy/OpenCV version.
"""
from __future__ import annotations

import csv
import sys
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

OUT_W, OUT_H = 1600, 1200
SS = 2  # supersampling factor for anti-aliased procedural rendering
W, H = OUT_W * SS, OUT_H * SS


# ----------------------------------------------------------------- helpers
def lowfreq(rng, h, w, cells):
    """Smooth random field with roughly `cells` features across the height."""
    small = rng.normal(0, 1, (cells, max(2, int(cells * w / h)))).astype(np.float32)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)


@lru_cache(maxsize=4)
def grid(h=H, w=W):
    """Pixel coordinates (cached; treat as read-only)."""
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    x.flags.writeable = False
    y.flags.writeable = False
    return x, y


def mask_from(draw, blur=0.0, h=H, w=W):
    """Anti-aliased float mask from a drawing callback on an 8-bit canvas."""
    m = np.zeros((h, w), np.uint8)
    draw(m)
    m = m.astype(np.float32) / 255.0
    if blur:
        m = cv2.GaussianBlur(m, (0, 0), blur)
    return m


def paint(img, mask, color):
    m = mask[..., None]
    if isinstance(color, np.ndarray) and color.ndim == 3:
        img[:] = img * (1 - m) + color * m
    else:
        img[:] = img * (1 - m) + np.asarray(color, np.float32) * m


def shadow(img, mask, dx, dy, blur, strength):
    m = np.roll(np.roll(mask, int(dy), 0), int(dx), 1)
    m = cv2.GaussianBlur(m, (0, 0), blur)
    img *= (1 - strength * m)[..., None]


def ellipse_mask(cx, cy, rx, ry, angle=0, blur=1.0):
    return mask_from(lambda m: cv2.ellipse(m, (int(cx), int(cy)), (int(rx), int(ry)),
                                           angle, 0, 360, 255, -1, cv2.LINE_AA), blur)


def ell_dist(cx, cy, rx, ry):
    x, y = grid()
    return np.sqrt(((x - cx) / rx) ** 2 + ((y - cy) / ry) ** 2)


def texture(rng, scale=0.04, cells=40):
    """Multiplicative micro-texture so flat surfaces aren't perfectly flat."""
    fine = cv2.GaussianBlur(rng.normal(0, 1, (H, W)).astype(np.float32), (0, 0), 1.2)
    return 1 + scale * (0.6 * fine / max(fine.std(), 1e-6) + 0.4 * lowfreq(rng, H, W, cells))


# ---------------------------------------------------------------- surfaces
def wood(rng, base=(0.30, 0.14, 0.055), plank=520, vertical=False):
    h, w = (W, H) if vertical else (H, W)
    x, y = grid(h, w)
    warp = lowfreq(rng, h, w, 5) * 40 + lowfreq(rng, h, w, 18) * 6
    rings = np.sin((y + warp) * 0.045 + 2.5 * np.sin(x * 0.0021))
    streaks = cv2.resize(rng.normal(0, 1, (h, max(4, w // 90))).astype(np.float32), (w, h),
                         interpolation=cv2.INTER_LINEAR)
    streaks = cv2.GaussianBlur(streaks, (0, 0), 1.0)
    idx = ((y + 130) // plank).astype(int)
    plank_tone = rng.uniform(0.82, 1.15, idx.max() + 2).astype(np.float32)[idx]
    gap = np.exp(-(((y + 130) % plank) ** 2) / 18.0) + np.exp(-(((y + 130) % plank - plank) ** 2) / 18.0)
    tone = plank_tone * (1 + 0.16 * rings + 0.10 * streaks) * (1 - 0.65 * gap)
    out = np.asarray(base, np.float32)[None, None, :] * tone[..., None]
    if vertical:
        out = np.ascontiguousarray(out.transpose(1, 0, 2))
    return np.clip(out, 0, None)


def marble(rng):
    x, y = grid()
    warp = lowfreq(rng, H, W, 4) * 90 + lowfreq(rng, H, W, 14) * 20
    veins = np.abs(np.sin((x * 0.6 + y + warp) * 0.006))
    veins2 = np.abs(np.sin((x - 0.4 * y + 0.7 * warp) * 0.011))
    v = np.exp(-veins / 0.035) * 0.55 + np.exp(-veins2 / 0.02) * 0.25
    base = np.full((H, W, 3), (0.70, 0.69, 0.66), np.float32) * texture(rng, 0.025)[..., None]
    return base * (1 - v[..., None] * np.array([0.55, 0.58, 0.62], np.float32))


def lighting(rng, strength=0.45, from_left=True):
    x, y = grid()
    g = (1 - x / W) if from_left else (x / W)
    return (1 - strength / 2 + strength * g * (0.8 + 0.2 * (1 - y / H)) + 0.04 * lowfreq(rng, H, W, 3))[..., None]


def bokeh_background(rng, top, warm=1.0):
    """Out-of-focus dining room: dark warm wall and blurred light discs."""
    bg = np.zeros((H, W, 3), np.float32)
    x, y = grid()
    bg[:] = np.array([0.045, 0.028, 0.018], np.float32) * warm
    bg *= (0.7 + 0.6 * lowfreq(rng, H, W, 3)[..., None] * 0.3 + 0.3)
    discs = np.zeros((H, W, 3), np.float32)
    for _ in range(70):
        cx, cy = rng.uniform(0, W), rng.uniform(0, top * 1.05)
        r = rng.uniform(25, 90)
        col = np.array([1.0, rng.uniform(0.55, 0.75), rng.uniform(0.2, 0.35)], np.float32)
        intensity = rng.uniform(0.15, 1.4)
        cv2.circle(discs, (int(cx), int(cy)), int(r), (col * intensity).tolist(), -1, cv2.LINE_AA)
    bg += cv2.GaussianBlur(discs, (0, 0), 6)
    # a couple of faint people/silhouettes and a doorway
    for _ in range(4):
        cx = rng.uniform(0.1, 0.9) * W
        m = ellipse_mask(cx, top * rng.uniform(0.55, 0.8), rng.uniform(90, 160), rng.uniform(220, 320), blur=4)
        bg = bg * (1 - 0.45 * m[..., None]) + 0.45 * m[..., None] * np.array([0.05, 0.035, 0.03], np.float32)
    return cv2.GaussianBlur(bg, (0, 0), 14)


# ------------------------------------------------------------------ objects
def plate(img, rng, cx, cy, r, ry=None, color=(0.80, 0.79, 0.75), light_dir=(-1, -1)):
    ry = ry or r
    body = ellipse_mask(cx, cy, r, ry, blur=1.2)
    shadow(img, body, 0.06 * r, 0.08 * ry, 0.06 * r, 0.45)
    d = ell_dist(cx, cy, r, ry)
    shade = 1 - 0.10 * d ** 2
    rim = 0.86 + 0.14 * np.clip((d - 0.80) / 0.2, 0, 1)
    well = 1 - 0.18 * np.exp(-((d - 0.76) ** 2) / 0.0012)
    tone = (shade * rim * well)[..., None]
    col = np.asarray(color, np.float32) * tone
    paint(img, body, col)
    x, y = grid()
    ang = np.arctan2((y - cy) / ry, (x - cx) / r)
    spec = np.exp(-((d - 0.92) ** 2) / 0.0015) * np.clip(np.cos(ang - np.arctan2(light_dir[1], light_dir[0])), 0, 1) ** 6
    img += (spec * body)[..., None] * 0.9


def pasta(img, rng, cx, cy, r):
    base = ellipse_mask(cx, cy, r, r * 0.92, blur=8)
    paint(img, base, (0.62, 0.40, 0.12))
    sauce_layer = np.zeros((H, W), np.uint8)
    for _ in range(14):
        a, rr = rng.uniform(0, 2 * np.pi), rng.uniform(0, 0.65) * r
        cv2.ellipse(sauce_layer, (int(cx + rr * np.cos(a)), int(cy + rr * np.sin(a))),
                    (int(rng.uniform(.12, .3) * r), int(rng.uniform(.08, .2) * r)), rng.uniform(0, 180),
                    0, 360, 255, -1, cv2.LINE_AA)
    sauce = cv2.GaussianBlur(sauce_layer.astype(np.float32) / 255, (0, 0), 6) * base
    paint(img, sauce * 0.9, (0.42, 0.05, 0.02))
    dark = np.array([0.30, 0.17, 0.04], np.float32)
    for i in range(420):
        a, rr = rng.uniform(0, 2 * np.pi), np.sqrt(rng.uniform(0, 1)) * r * 0.95
        px, py = cx + rr * np.cos(a), cy + rr * np.sin(a)
        ang = rng.uniform(0, 2 * np.pi)
        pts = []
        for _ in range(int(rng.integers(12, 30))):
            ang += rng.normal(0, 0.28)
            px += 11 * np.cos(ang); py += 11 * np.sin(ang)
            if (px - cx) ** 2 + (py - cy) ** 2 > (r * 0.97) ** 2:
                break
            pts.append((int(px), int(py)))
        if len(pts) < 3:
            continue
        pts = np.array(pts, np.int32).reshape(-1, 1, 2)
        sauced = rng.uniform() < 0.25
        fill = np.array([0.78, 0.30, 0.08] if sauced else [0.88, 0.62, 0.22], np.float32) * rng.uniform(0.85, 1.1)
        cv2.polylines(img, [pts], False, dark.tolist(), 14)
        cv2.polylines(img, [pts], False, fill.tolist(), 10)
        cv2.polylines(img, [pts - np.array([2, 3], np.int32)], False, (fill * 1.35 + 0.08).tolist(), 2)
    basil(img, rng, [(cx + rng.uniform(-.6, .6) * r, cy + rng.uniform(-.6, .6) * r, rng.uniform(30, 55)) for _ in range(9)])
    for _ in range(900):
        a, rr = rng.uniform(0, 2 * np.pi), np.sqrt(rng.uniform(0, 1)) * r * 0.9
        s = int(rng.integers(2, 6))
        cv2.circle(img, (int(cx + rr * np.cos(a)), int(cy + rr * np.sin(a))), s, (0.95, 0.90, 0.70), -1)


def basil(img, rng, leaves):
    """Draw leaves [(cx, cy, size), ...] with one shared shadow/paint pass."""
    mask = np.zeros((H, W), np.uint8)
    color = np.zeros((H, W, 3), np.float32)
    veins = []
    for cx, cy, size in leaves:
        ang = rng.uniform(0, 180)
        g = (np.array([0.05, 0.20, 0.025], np.float32) * rng.uniform(0.8, 1.2)).tolist()
        args = ((int(cx), int(cy)), (int(size), int(size * 0.48)), ang, 0, 360)
        cv2.ellipse(mask, *args, 255, -1, cv2.LINE_AA)
        cv2.ellipse(color, *args, g, -1, cv2.LINE_AA)
        t = np.deg2rad(ang)
        veins.append(((int(cx - size * np.cos(t)), int(cy - size * np.sin(t))),
                      (int(cx + size * np.cos(t)), int(cy + size * np.sin(t)))))
    m = cv2.GaussianBlur(mask.astype(np.float32) / 255, (0, 0), 1)
    shadow(img, m, 4, 6, 6, 0.35)
    img[:] = img * (1 - m[..., None]) + color * m[..., None]
    for p1, p2 in veins:
        cv2.line(img, p1, p2, (0.12, 0.32, 0.06), 2, cv2.LINE_AA)


def cutlery(img, rng, x0, y0, length, kind="fork", angle=0.0):
    t = np.deg2rad(angle)
    def P(u, v):
        return (int(x0 + u * np.cos(t) - v * np.sin(t)), int(y0 + u * np.sin(t) + v * np.cos(t)))
    def draw(m):
        cv2.line(m, P(0, 0), P(length * 0.62, 0), 255, 26, cv2.LINE_AA)
        if kind == "fork":
            cv2.line(m, P(length * 0.62, 0), P(length * 0.72, 0), 255, 40, cv2.LINE_AA)
            for v in (-18, -6, 6, 18):
                cv2.line(m, P(length * 0.72, v), P(length, v), 255, 7, cv2.LINE_AA)
        else:
            cv2.ellipse(m, P(length * 0.82, 4), (int(length * 0.2), 22), angle, 0, 360, 255, -1, cv2.LINE_AA)
    m = mask_from(draw, 1)
    shadow(img, m, 10, 14, 10, 0.5)
    x, y = grid()
    metal = 0.42 + 0.25 * np.sin((x * np.sin(t) - y * np.cos(t)) * 0.12) ** 2
    col = np.stack([metal, metal * 1.0, metal * 1.03], -1)
    paint(img, m, col)
    hl = mask_from(lambda q: cv2.line(q, P(length * 0.05, -6), P(length * 0.58, -6), 255, 3, cv2.LINE_AA), 1.5)
    img += (hl * m)[..., None] * 1.2


def napkin(img, rng, x0, y0, w, h, color=(0.62, 0.60, 0.55), angle=0.0):
    rect = ((x0 + w / 2, y0 + h / 2), (w, h), angle)
    box = cv2.boxPoints(rect).astype(np.int32)
    m = mask_from(lambda q: cv2.fillPoly(q, [box], 255, cv2.LINE_AA), 2)
    shadow(img, m, 8, 12, 14, 0.35)
    folds = 1 + 0.10 * lowfreq(rng, H, W, 10) + 0.04 * texture(rng, 1.0, 60)
    paint(img, m, np.asarray(color, np.float32) * folds[..., None])


def water_glass_top(img, cx, cy, r):
    m = ellipse_mask(cx, cy, r, r, blur=1)
    shadow(img, m, r * 0.15, r * 0.2, r * 0.2, 0.25)
    d = ell_dist(cx, cy, r, r)
    ring = np.exp(-((d - 0.95) ** 2) / 0.0008) * 0.9 + np.exp(-((d - 0.78) ** 2) / 0.002) * 0.35
    img *= (1 - 0.18 * m)[..., None]
    img += (ring * m)[..., None] * np.array([0.85, 0.9, 0.95], np.float32)
    caustic = ellipse_mask(cx + 0.35 * r, cy + 0.3 * r, r * 0.25, r * 0.1, 35, blur=10)
    img += caustic[..., None] * 0.5


def pizza(img, rng, cx, cy, r):
    board = ellipse_mask(cx, cy, r * 1.12, r * 1.12, blur=1)
    shadow(img, board, 20, 26, 24, 0.5)
    paint(img, board, wood(rng, base=(0.42, 0.25, 0.11), plank=10_000, vertical=True))
    crust = ellipse_mask(cx, cy, r, r, blur=3)
    paint(img, crust, np.array([0.62, 0.36, 0.12], np.float32) * texture(rng, 0.12, 80)[..., None])
    for _ in range(160):  # char spots on the rim
        a = rng.uniform(0, 2 * np.pi); rr = r * rng.uniform(0.86, 0.99)
        cv2.circle(img, (int(cx + rr * np.cos(a)), int(cy + rr * np.sin(a))), int(rng.integers(3, 11)),
                   (0.12, 0.06, 0.03), -1, cv2.LINE_AA)
    sauce = ellipse_mask(cx, cy, r * 0.84, r * 0.84, blur=6)
    paint(img, sauce, np.array([0.50, 0.08, 0.03], np.float32) * texture(rng, 0.15, 50)[..., None])
    cheese = np.zeros((H, W), np.uint8)
    for _ in range(140):
        a, rr = rng.uniform(0, 2 * np.pi), np.sqrt(rng.uniform(0, 1)) * r * 0.78
        cv2.ellipse(cheese, (int(cx + rr * np.cos(a)), int(cy + rr * np.sin(a))),
                    (int(rng.uniform(20, 70)), int(rng.uniform(15, 50))), rng.uniform(0, 180), 0, 360, 255, -1)
    cheese_m = cv2.GaussianBlur(cheese.astype(np.float32) / 255, (0, 0), 5) * sauce
    paint(img, cheese_m * 0.92, np.array([0.92, 0.74, 0.38], np.float32) * texture(rng, 0.15, 70)[..., None])
    for _ in range(11):
        a, rr = rng.uniform(0, 2 * np.pi), np.sqrt(rng.uniform(0.05, 1)) * r * 0.68
        px, py, pr = cx + rr * np.cos(a), cy + rr * np.sin(a), rng.uniform(48, 62)
        p = ellipse_mask(px, py, pr, pr * rng.uniform(.9, 1), blur=1.5)
        shadow(img, p, 3, 4, 4, 0.4)
        dd = ell_dist(px, py, pr, pr)
        paint(img, p, np.array([0.40, 0.06, 0.035], np.float32) * (1 - 0.35 * dd ** 4)[..., None])
        img += (ellipse_mask(px - pr * .3, py - pr * .3, pr * .2, pr * .12, 30, blur=4))[..., None] * 0.5
    basil(img, rng, [(cx + rng.uniform(-.55, .55) * r, cy + rng.uniform(-.55, .55) * r, rng.uniform(35, 60)) for _ in range(7)])
    for k in range(4):  # slice cuts
        a = k * np.pi / 4 + 0.2
        cv2.line(img, (int(cx - r * np.cos(a)), int(cy - r * np.sin(a))),
                 (int(cx + r * np.cos(a)), int(cy + r * np.sin(a))), (0.18, 0.05, 0.02), 4, cv2.LINE_AA)


def latte(img, rng, cx, cy, r):
    plate(img, rng, cx + 10, cy + 20, r * 1.75, color=(0.80, 0.80, 0.78))
    cup = ellipse_mask(cx, cy, r, r, blur=1)
    shadow(img, cup, 25, 35, 30, 0.45)
    paint(img, cup, (0.82, 0.82, 0.80))
    handle = mask_from(lambda m: cv2.ellipse(m, (int(cx + r * 1.15), int(cy)), (int(r * 0.32), int(r * 0.13)),
                                             0, 0, 360, 255, -1, cv2.LINE_AA), 1)
    paint(img, handle, (0.78, 0.78, 0.76))
    coffee = ellipse_mask(cx, cy, r * 0.86, r * 0.86, blur=2)
    paint(img, coffee, np.array([0.30, 0.15, 0.05], np.float32) * texture(rng, 0.10, 90)[..., None])
    heart = mask_from(lambda m: (cv2.circle(m, (int(cx - r * .2), int(cy - r * .12)), int(r * .27), 255, -1, cv2.LINE_AA),
                                 cv2.circle(m, (int(cx + r * .2), int(cy - r * .12)), int(r * .27), 255, -1, cv2.LINE_AA),
                                 cv2.fillPoly(m, [np.array([(cx - r * .45, cy - r * .02), (cx + r * .45, cy - r * .02),
                                                            (cx, cy + r * .52)], np.int32)], 255, cv2.LINE_AA)), 5)
    paint(img, heart, np.array([0.86, 0.74, 0.55], np.float32) * texture(rng, 0.05, 60)[..., None])
    for k in range(5):  # rosetta streaks inside the heart
        yy = int(cy - r * .1 + k * r * .09)
        cv2.ellipse(img, (int(cx), yy), (int(r * (.3 - .05 * k)), int(r * .04)), 0, 0, 180, (0.45, 0.25, 0.10), 3, cv2.LINE_AA)
    d = ell_dist(cx, cy, r, r)
    img += (np.exp(-((d - 0.93) ** 2) / 0.0015) * cup)[..., None] * 0.35
    cutlery(img, rng, cx + r * 0.9, cy + r * 1.05, r * 0.9, kind="spoon", angle=-25)


def wine_glass(img, cx, base_y, h, fill=(0.17, 0.008, 0.02)):
    bowl_w, bowl_h = h * 0.26, h * 0.42
    top = base_y - h
    bowl = ellipse_mask(cx, top + bowl_h * 0.55, bowl_w, bowl_h * 0.55, blur=1.5)
    img *= (1 - 0.12 * bowl)[..., None]
    wine = bowl * (grid()[1] > top + bowl_h * 0.45)
    paint(img, cv2.GaussianBlur(wine, (0, 0), 1.5), fill)
    surface = ellipse_mask(cx, top + bowl_h * 0.45, bowl_w * 0.93, bowl_h * 0.06, blur=2)
    paint(img, surface * 0.9, (0.34, 0.03, 0.05))
    x, y = grid()
    edge = np.exp(-((ell_dist(cx, top + bowl_h * 0.55, bowl_w, bowl_h * 0.55) - 1) ** 2) / 0.0012)
    img += (edge * (y < top + bowl_h * 1.05))[..., None] * 0.55
    hl = ellipse_mask(cx - bowl_w * 0.55, top + bowl_h * 0.5, bowl_w * 0.08, bowl_h * 0.32, 8, blur=5)
    img += hl[..., None] * 1.6
    stem = mask_from(lambda m: cv2.line(m, (int(cx), int(top + bowl_h * 1.08)), (int(cx), int(base_y)), 255, 12, cv2.LINE_AA), 1)
    img += stem[..., None] * 0.35
    foot = ellipse_mask(cx, base_y, bowl_w * 0.85, h * 0.035, blur=1.5)
    img += foot[..., None] * 0.30


def candle(img, cx, cy, size):
    holder = mask_from(lambda m: cv2.rectangle(m, (int(cx - size), int(cy - size * 1.6)), (int(cx + size), int(cy)), 255, -1, cv2.LINE_AA), 2)
    paint(img, holder, (0.55, 0.32, 0.10))
    x, y = grid()
    glow_r = size * 9
    glow = np.exp(-(((x - cx) ** 2 + (y - cy + size * 1.9) ** 2) / (2 * glow_r ** 2)))
    img *= (0.45 + 0.9 * glow)[..., None]  # candle light falls off across the table
    img += glow[..., None] * np.array([0.30, 0.14, 0.05], np.float32)
    flame = ellipse_mask(cx, cy - size * 1.95, size * 0.22, size * 0.55, blur=3)
    img += flame[..., None] * np.array([9.0, 6.0, 2.5], np.float32)


def cake_slice(img, rng, cx, cy, s):
    pts = np.array([(cx - s, cy), (cx + s * 0.9, cy + s * 0.15), (cx + s * 0.95, cy - s * 0.95), (cx - s * 0.95, cy - s * 1.1)], np.int32)
    m = mask_from(lambda q: cv2.fillPoly(q, [pts], 255, cv2.LINE_AA), 1.5)
    shadow(img, m, 30, 18, 28, 0.55)
    x, y = grid()
    rel = (cy - y) / s  # 0 at bottom, ~1 at top
    sponge = np.array([0.62, 0.38, 0.16], np.float32) * texture(rng, 0.22, 120)[..., None]
    cream = np.array([0.88, 0.82, 0.70], np.float32) * texture(rng, 0.05, 80)[..., None]
    layers = ((np.abs(rel - 0.33) < 0.06) | (np.abs(rel - 0.66) < 0.06) | (rel > 0.9)).astype(np.float32)
    layers = cv2.GaussianBlur(layers, (0, 0), 2)[..., None]
    paint(img, m, sponge * (1 - layers) + cream * layers)
    for _ in range(260):  # sponge pores
        px = rng.uniform(cx - s * .9, cx + s * .85); py = rng.uniform(cy - s * .9, cy - s * .05)
        if m[int(py), int(px)] > 0.9:
            cv2.circle(img, (int(px), int(py)), int(rng.integers(2, 6)), (0.30, 0.17, 0.06), -1, cv2.LINE_AA)
    straw = ellipse_mask(cx, cy - s * 1.22, s * 0.28, s * 0.22, blur=1.5)
    shadow(img, straw, 6, 10, 8, 0.4)
    paint(img, straw, (0.62, 0.03, 0.03))
    for _ in range(40):
        a, rr = rng.uniform(0, 2 * np.pi), rng.uniform(0, 0.8)
        cv2.circle(img, (int(cx + rr * s * .28 * np.cos(a)), int(cy - s * 1.22 + rr * s * .22 * np.sin(a))), 3, (0.9, 0.75, 0.2), -1)
    img += ellipse_mask(cx - s * .1, cy - s * 1.3, s * .08, s * .04, 20, blur=4)[..., None] * 1.0
    for k in range(6):  # chocolate drizzle on the plate
        xs = np.linspace(cx - s * 1.6, cx + s * 1.6, 40)
        ys = cy + s * 0.35 + k * 14 + 18 * np.sin(xs * 0.01 + k)
        cv2.polylines(img, [np.stack([xs, ys], 1).astype(np.int32).reshape(-1, 1, 2)], False, (0.08, 0.03, 0.015), 7, cv2.LINE_AA)


# ------------------------------------------------------------------ scenes
def scene_pasta(rng):
    img = wood(rng)
    napkin(img, rng, W * 0.70, H * 0.08, W * 0.22, H * 0.55, angle=8)
    plate(img, rng, W * 0.43, H * 0.52, H * 0.40)
    pasta(img, rng, W * 0.43, H * 0.52, H * 0.25)
    cutlery(img, rng, W * 0.72, H * 0.84, H * 0.55, "fork", -82)
    cutlery(img, rng, W * 0.80, H * 0.86, H * 0.58, "spoon", -86)
    water_glass_top(img, W * 0.14, H * 0.20, H * 0.12)
    return img * lighting(rng, 0.5)


def scene_pizza(rng):
    img = wood(rng, base=(0.20, 0.10, 0.045), plank=600)
    napkin(img, rng, W * 0.03, H * 0.62, W * 0.18, H * 0.33, color=(0.55, 0.10, 0.08), angle=-6)
    pizza(img, rng, W * 0.52, H * 0.50, H * 0.40)
    water_glass_top(img, W * 0.88, H * 0.18, H * 0.11)
    return img * lighting(rng, 0.4, from_left=False)


def scene_coffee(rng):
    img = marble(rng)
    latte(img, rng, W * 0.46, H * 0.48, H * 0.21)
    napkin(img, rng, W * 0.76, H * 0.55, W * 0.15, H * 0.30, color=(0.75, 0.72, 0.66), angle=12)
    return img * lighting(rng, 0.35)


def table_in_perspective(rng, horizon):
    flat = wood(rng, base=(0.26, 0.13, 0.055), plank=700, vertical=True)
    src = np.float32([[0, 0], [W, 0], [W, H], [0, H]])
    dst = np.float32([[W * 0.18, horizon], [W * 0.82, horizon], [W * 1.6, H], [-W * 0.6, H]])
    persp = cv2.warpPerspective(flat, cv2.getPerspectiveTransform(src, dst), (W, H), flags=cv2.INTER_LINEAR,
                                borderMode=cv2.BORDER_REFLECT)
    far = cv2.GaussianBlur(persp, (0, 0), 7)
    _, y = grid()
    t = np.clip((y - horizon) / (H * 0.45), 0, 1)[..., None]  # shallow depth of field
    persp = far * (1 - t) + persp * t
    return persp, (y >= horizon).astype(np.float32)


def scene_wine(rng):
    horizon = H * 0.46
    img = bokeh_background(rng, horizon)
    table, tmask = table_in_perspective(rng, horizon)
    paint(img, cv2.GaussianBlur(tmask, (0, 0), 2), table)
    plate(img, rng, W * 0.70, H * 0.80, W * 0.18, H * 0.07)
    wine_glass(img, W * 0.40, H * 0.86, H * 0.62)
    wine_glass(img, W * 0.58, H * 0.74, H * 0.50, fill=(0.22, 0.012, 0.025))
    candle(img, W * 0.20, H * 0.80, H * 0.05)
    return img


def scene_dessert(rng):
    horizon = H * 0.40
    img = bokeh_background(rng, horizon, warm=1.4)
    table, tmask = table_in_perspective(rng, horizon)
    paint(img, cv2.GaussianBlur(tmask, (0, 0), 2), table)
    img *= lighting(rng, 0.35)
    plate(img, rng, W * 0.50, H * 0.72, W * 0.33, H * 0.15)
    cake_slice(img, rng, W * 0.50, H * 0.74, H * 0.26)
    cutlery(img, rng, W * 0.80, H * 0.93, H * 0.45, "fork", -12)
    return img


def scene_room(rng):
    img = np.zeros((H, W, 3), np.float32)
    x, y = grid()
    horizon = H * 0.58
    wall = np.array([0.30, 0.18, 0.11], np.float32) * texture(rng, 0.05, 20)[..., None]
    img[:] = wall
    wains = (y > H * 0.40).astype(np.float32)[..., None]
    img[:] = img * (1 - wains) + wains * np.array([0.12, 0.065, 0.035], np.float32) * texture(rng, .08, 40)[..., None]
    for k in range(12):
        xx = int(W * (0.05 + k * 0.08))
        cv2.line(img, (xx, int(H * .40)), (xx, int(horizon)), (0.05, 0.025, 0.012), 6)
    win = mask_from(lambda m: cv2.rectangle(m, (int(W * .04), int(H * .08)), (int(W * .30), int(H * .52)), 255, -1), 2)
    street = np.zeros_like(img); street[:] = (2.2, 2.3, 2.5)
    street += lowfreq(rng, H, W, 6)[..., None] * 0.4
    for _ in range(12):
        cv2.rectangle(street, (int(rng.uniform(W * .04, W * .28)), int(rng.uniform(H * .2, H * .45))),
                      (int(rng.uniform(W * .06, W * .30)), int(H * .52)), (0.6, 0.55, 0.5), -1)
    paint(img, win, cv2.GaussianBlur(street, (0, 0), 12))
    for xx in (0.17,):
        cv2.line(img, (int(W * xx), int(H * .08)), (int(W * xx), int(H * .52)), (0.06, 0.04, 0.03), 18)
    cv2.line(img, (int(W * .04), int(H * .30)), (int(W * .30), int(H * .30)), (0.06, 0.04, 0.03), 14)
    floor = (y >= horizon).astype(np.float32)
    tiles = ((((x - W / 2) / np.maximum(y - H * 0.35, 1) * 6).astype(int) + ((1 / np.maximum(y - H * .35, 1)) * 2600).astype(int)) % 2)
    fl = np.where(tiles[..., None] == 1, np.array([0.45, 0.42, 0.38], np.float32), np.array([0.10, 0.09, 0.08], np.float32))
    paint(img, floor, fl * texture(rng, 0.06, 40)[..., None])
    for i, (tx, ty, tw) in enumerate([(0.42, 0.62, 0.20), (0.72, 0.64, 0.22), (0.25, 0.80, 0.30), (0.66, 0.86, 0.34)]):
        top = mask_from(lambda m: cv2.ellipse(m, (int(W * tx), int(H * ty)), (int(W * tw / 2), int(H * tw * .12)), 0, 0, 360, 255, -1, cv2.LINE_AA), 1.5)
        legs = mask_from(lambda m: cv2.rectangle(m, (int(W * tx) - 12, int(H * ty)), (int(W * tx) + 12, int(H * (ty + tw * .45))), 255, -1), 1)
        paint(img, legs, (0.04, 0.03, 0.02))
        shadow(img, top, 0, H * 0.06, 40, 0.5)
        paint(img, top, np.array([0.70, 0.68, 0.62], np.float32) * texture(rng, .05, 30)[..., None])
        for side in (-1, 1):
            cx = W * (tx + side * tw * 0.62)
            chair = mask_from(lambda m: cv2.rectangle(m, (int(cx - 50), int(H * (ty - tw * .35))), (int(cx + 50), int(H * (ty + tw * .4))), 255, -1, cv2.LINE_AA), 2)
            paint(img, chair, (0.07, 0.04, 0.025))
        candle(img, W * tx, H * ty, 14)
    for lx in (0.40, 0.60, 0.80):
        cv2.line(img, (int(W * lx), 0), (int(W * lx), int(H * .17)), (0.02, 0.02, 0.02), 4)
        shade = ellipse_mask(W * lx, H * .19, 95, 55, blur=2)
        paint(img, shade * (y < H * .19), (0.05, 0.04, 0.03))
        glow = np.exp(-(((x - W * lx) ** 2 + (y - H * .2) ** 2) / (2 * 140 ** 2)))
        img += glow[..., None] * np.array([1.6, 1.0, 0.45], np.float32)
        img *= (0.9 + 0.25 * np.exp(-(((x - W * lx) ** 2) / (2 * (W * .12) ** 2)))[..., None])
    leaves = []
    for px in (0.92, 0.34):  # potted plants
        for _ in range(60):
            a, rr = rng.uniform(0, 2 * np.pi), rng.uniform(0, 1)
            leaves.append((W * px + rr * 120 * np.cos(a), H * 0.47 + rr * 140 * np.sin(a), rng.uniform(30, 50)))
    basil(img, rng, leaves)
    return img * 2.6


# ------------------------------------------------------------- camera model
def shake_kernel(rng, length):
    """Hand-shake trajectory: a short smooth random walk, not a straight line."""
    n = 64
    ang = rng.uniform(0, np.pi)
    turn = np.cumsum(rng.normal(0, 0.12, n))
    xs = np.cumsum(np.cos(ang + turn)); ys = np.cumsum(np.sin(ang + turn))
    xs, ys = xs - xs.mean(), ys - ys.mean()
    span = max(np.ptp(xs), np.ptp(ys), 1e-6)
    xs, ys = xs / span * length, ys / span * length
    size = int(length * 1.3) | 1
    k = np.zeros((size, size), np.uint8)
    pts = np.stack([xs + size / 2, ys + size / 2], 1).astype(np.int32).reshape(-1, 1, 2)
    cv2.polylines(k, [pts], False, 255, 1, cv2.LINE_AA)
    k = k.astype(np.float32)
    return k / k.sum()


def disk_kernel(radius):
    size = int(radius * 2 + 3) | 1
    k = mask_from(lambda m: cv2.circle(m, (size // 2, size // 2), int(radius), 255, -1, cv2.LINE_AA), 0, size, size)
    return k / k.sum()


def capture(scene, rng, exposure=1.0, shake=0.0, defocus=0.0, haze=0.0, iso_gain=1.0,
            reframe=(0.0, 0.0, 0.0)):
    """Photograph a linear-light scene with a simple phone-camera model."""
    dx, dy, rot = reframe
    m = cv2.getRotationMatrix2D((W / 2, H / 2), rot, 1.03)
    m[:, 2] += (dx * SS, dy * SS)
    img = cv2.warpAffine(scene, m, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    img = img * exposure
    if defocus:
        img = cv2.filter2D(img, -1, disk_kernel(defocus * SS))
    if shake:
        img = cv2.filter2D(img, -1, shake_kernel(rng, shake * SS))
    img = cv2.resize(img, (OUT_W, OUT_H), interpolation=cv2.INTER_AREA)
    if haze:  # greasy lens / window glare: veiling light from bright regions
        veil = cv2.GaussianBlur(img, (0, 0), 120)
        img = img * (1 - haze * 0.5) + haze * (0.6 * veil + 0.12)
    y, x = np.mgrid[0:OUT_H, 0:OUT_W].astype(np.float32)
    rr = ((x - OUT_W / 2) ** 2 + (y - OUT_H / 2) ** 2) / ((OUT_W / 2) ** 2 + (OUT_H / 2) ** 2)
    img *= (1 - 0.30 * rr)[..., None]
    # Sensor: photon shot noise + read noise, scaled by ISO gain in dim light.
    full_well = 900.0 / iso_gain
    sig = np.clip(img, 0, None)
    noise = rng.normal(0, 1, img.shape).astype(np.float32)
    img = sig + noise * np.sqrt(sig / full_well + (0.0012 * iso_gain) ** 2)
    # Phone tone curve: highlight shoulder then sRGB encoding.
    white = 2.2
    img = np.clip(img, 0, None)
    img = img * (1 + img / white ** 2) / (1 + img)
    img = np.where(img <= 0.0031308, 12.92 * img, 1.055 * np.power(np.clip(img, 1e-8, None), 1 / 2.4) - 0.055)
    img = np.clip(img, 0, 1)
    img = 0.6 * img + 0.4 * img * img * (3 - 2 * img)  # phone-style midtone contrast S-curve
    out = np.clip(img * 255, 0, 255).astype(np.uint8)
    # Phones denoise before sharpening; dim-light (high ISO) shots more strongly.
    strength = 2.0 + 2.2 * iso_gain
    out = cv2.fastNlMeansDenoisingColored(out, None, strength, strength, 5, 15).astype(np.float32)
    blurred = cv2.GaussianBlur(out, (0, 0), 1.0)
    out = np.clip(out * 1.5 - blurred * 0.5, 0, 255)  # in-camera sharpening
    return out.astype(np.uint8)


# ---------------------------------------------------------- the photo session
# (filename, scene, capture settings, ground-truth note)
SESSION = [
    ("IMG_4101.jpg", "room", dict(exposure=1.5, reframe=(0, 0, 0)), "good: dining room on arrival"),
    ("IMG_4102.jpg", "room", dict(exposure=30.0, reframe=(-30, 10, 1.0)), "too bright: exposed for the dark corner, window blown out"),
    ("IMG_4103.jpg", "pasta", dict(exposure=1.1, shake=26, reframe=(12, -8, 0.6)), "blurry: hand shake"),
    ("IMG_4104.jpg", "pasta", dict(exposure=1.1, reframe=(0, 0, 0)), "good: the keeper"),
    ("IMG_4105.jpg", "pasta", dict(exposure=0.10, iso_gain=4, reframe=(-10, 6, -0.5)), "too dark: underexposed, noisy"),
    ("IMG_4106.jpg", "wine", dict(exposure=0.07, iso_gain=6, reframe=(8, 0, 0.4)), "too dark: candlelight, very underexposed"),
    ("IMG_4107.jpg", "wine", dict(exposure=0.45, iso_gain=1.2, reframe=(0, 0, 0)), "borderline: a little dark, shallow focus (Studio asks before editing)"),
    ("IMG_4108.jpg", "wine", dict(exposure=0.9, iso_gain=2, shake=34, reframe=(-6, 4, -0.8)), "blurry: slow shutter in dim light"),
    ("IMG_4109.jpg", "pizza", dict(exposure=1.0, defocus=9, reframe=(6, -4, 0.3)), "blurry: missed focus"),
    ("IMG_4110.jpg", "pizza", dict(exposure=1.0, reframe=(0, 0, 0)), "good"),
    ("IMG_4111.jpg", "pizza", dict(exposure=0.95, haze=0.55, reframe=(-12, 8, 0)), "hazy: smudged lens, washed out"),
    ("IMG_4112.jpg", "dessert", dict(exposure=1.0, reframe=(0, 0, 0)), "good"),
    ("IMG_4113.jpg", "dessert", dict(exposure=0.11, iso_gain=3, reframe=(10, 6, 0.5)), "too dark"),
    ("IMG_4114.jpg", "coffee", dict(exposure=0.9, reframe=(0, 0, 0)), "good"),
    ("IMG_4115.heic", "coffee", dict(exposure=0.9, shake=18, reframe=(14, -10, 1.2)), "blurry: hand shake (iPhone HEIC)"),
    ("IMG_4116.jpg", "coffee", dict(exposure=2.6, reframe=(-8, 0, -0.4)), "too bright: overexposed"),
]

SCENES = {"room": scene_room, "pasta": scene_pasta, "wine": scene_wine,
          "pizza": scene_pizza, "dessert": scene_dessert, "coffee": scene_coffee}


def generate(folder: Path) -> list[dict]:
    folder.mkdir(parents=True, exist_ok=True)
    rendered: dict[str, np.ndarray] = {}
    rows = []
    for i, (name, scene, settings, note) in enumerate(SESSION):
        if scene not in rendered:
            rendered[scene] = SCENES[scene](np.random.default_rng(4100 + len(rendered)))
        photo = capture(rendered[scene], np.random.default_rng(9000 + i), **settings)
        rgb = Image.fromarray(photo)
        path = folder / name
        if path.suffix == ".heic":
            from pillow_heif import register_heif_opener
            register_heif_opener()
            rgb.save(path, quality=88)
        else:
            rgb.save(path, quality=90, optimize=True)
        rows.append({"file": name, "scene": scene, "condition": note})
        print(f"{name:14} {scene:8} {note}")
    with (folder / "ground_truth.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["file", "scene", "condition"])
        writer.writeheader()
        writer.writerows(rows)
    return rows


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    generate(Path(sys.argv[1]) if len(sys.argv) > 1 else root / "demo_photos" / "restaurant")
