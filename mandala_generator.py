"""
Procedural sorcerer-mandala generator.

Draws a symmetric spell circle (concentric rings, radial spokes, tick marks,
octagram / hexagram geometry, rune band, petal arcs) with Pillow at 2x
super-sampling, then down-samples with Lanczos for clean anti-aliased lines.
The result is cached as a transparent RGBA PNG and only regenerated when the
file is missing (or force=True).
"""
from __future__ import annotations

import math
import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

import config

SS = 2  # super-sampling factor


def _circle(d: ImageDraw.ImageDraw, c: float, r: float, w: float, fill=255):
    d.ellipse((c - r, c - r, c + r, c + r), outline=fill, width=max(1, int(round(w))))


def _polar(c: float, r: float, ang_deg: float):
    a = math.radians(ang_deg)
    return c + r * math.cos(a), c + r * math.sin(a)


def _polygon(d, c, r, n, rot, w, fill=255):
    pts = [_polar(c, r, rot + i * 360.0 / n) for i in range(n)]
    d.line(pts + [pts[0]], fill=fill, width=int(round(w)), joint="curve")


def _rune(d, cx, cy, size, ang, rng: random.Random, w):
    """A small rune-like glyph built from strokes on a 3x3 grid, rotated to
    face the centre of the circle."""
    grid = [(-1, -1), (0, -1), (1, -1), (-1, 0), (0, 0), (1, 0), (-1, 1), (0, 1), (1, 1)]
    ca, sa = math.cos(ang), math.sin(ang)

    def tp(p):
        x, y = p[0] * size * 0.5, p[1] * size * 0.5
        return cx + x * ca - y * sa, cy + x * sa + y * ca

    # spine stroke gives every glyph a consistent "alphabet" feel
    d.line([tp((0, -1)), tp((0, 1))], fill=255, width=int(w))
    for _ in range(rng.randint(2, 3)):
        a, b = rng.sample(grid, 2)
        if a == b:
            continue
        d.line([tp(a), tp(b)], fill=255, width=int(w))
    if rng.random() < 0.5:
        p = tp(rng.choice(grid))
        rr = size * 0.12
        d.ellipse((p[0] - rr, p[1] - rr, p[0] + rr, p[1] + rr), outline=255, width=int(w))


def _draw_mandala(S: int) -> Image.Image:
    img = Image.new("L", (S, S), 0)
    d = ImageDraw.Draw(img)
    c = S / 2.0
    R = S * 0.485
    u = S / 1024.0  # 1 "unit" = 1px at 1024 resolution
    rng = random.Random(1337)

    # --- outer frame ------------------------------------------------------
    _circle(d, c, R * 0.995, 2.0 * u)
    _circle(d, c, R * 0.965, 4.0 * u)
    _circle(d, c, R * 0.905, 1.6 * u)
    # fine tick marks between 0.905R and 0.965R
    for i in range(240):
        ang = i * 1.5
        long_tick = i % 10 == 0
        mid_tick = i % 5 == 0
        r0 = R * (0.905 if long_tick else (0.925 if mid_tick else 0.94))
        d.line([_polar(c, r0, ang), _polar(c, R * 0.962, ang)], fill=255,
               width=int(round((2.4 if long_tick else 1.4) * u)))
    # tiny dots just outside
    for i in range(48):
        x, y = _polar(c, R * 0.98, i * 7.5 + 3.75)
        rr = 2.2 * u
        d.ellipse((x - rr, y - rr, x + rr, y + rr), fill=255)

    # --- rune band ----------------------------------------------------------
    _circle(d, c, R * 0.885, 2.0 * u)
    _circle(d, c, R * 0.775, 2.0 * u)
    n_runes = 28
    for i in range(n_runes):
        ang = i * 360.0 / n_runes
        x, y = _polar(c, R * 0.83, ang)
        _rune(d, x, y, R * 0.075, math.radians(ang + 90), rng, 2.2 * u)
        # separators
        sa = ang + 180.0 / n_runes
        d.line([_polar(c, R * 0.79, sa), _polar(c, R * 0.87, sa)], fill=255, width=int(1.2 * u))

    # --- octagram (two squares) + vertex circles ---------------------------
    _polygon(d, c, R * 0.765, 4, 0, 2.6 * u)
    _polygon(d, c, R * 0.765, 4, 45, 2.6 * u)
    for i in range(8):
        x, y = _polar(c, R * 0.765, i * 45)
        rr = R * 0.045
        d.ellipse((x - rr, y - rr, x + rr, y + rr), outline=255, width=int(2 * u))
        rr2 = R * 0.014
        d.ellipse((x - rr2, y - rr2, x + rr2, y + rr2), fill=255)

    # --- middle rings + dotted ring ---------------------------------------
    _circle(d, c, R * 0.62, 3.2 * u)
    _circle(d, c, R * 0.595, 1.4 * u)
    for i in range(72):
        x, y = _polar(c, R * 0.55, i * 5)
        rr = (2.6 if i % 2 == 0 else 1.5) * u
        d.ellipse((x - rr, y - rr, x + rr, y + rr), fill=255)
    _circle(d, c, R * 0.505, 1.6 * u)

    # --- hexagram ------------------------------------------------------------
    _polygon(d, c, R * 0.59, 3, -90, 2.2 * u)
    _polygon(d, c, R * 0.59, 3, 90, 2.2 * u)

    # --- radial spokes ------------------------------------------------------
    for i in range(36):
        ang = i * 10 + 5
        r0 = R * (0.2 if i % 3 == 0 else 0.3)
        d.line([_polar(c, r0, ang), _polar(c, R * 0.5, ang)], fill=255,
               width=int(round((2.0 if i % 3 == 0 else 1.1) * u)))

    # --- petal arcs (flower geometry) --------------------------------------
    pr = R * 0.24
    for i in range(12):
        px, py = _polar(c, R * 0.24, i * 30)
        d.ellipse((px - pr, py - pr, px + pr, py + pr), outline=255, width=int(1.5 * u))

    # --- inner core ----------------------------------------------------------
    _circle(d, c, R * 0.485, 2.4 * u)
    _circle(d, c, R * 0.2, 2.6 * u)
    _circle(d, c, R * 0.17, 1.2 * u)
    _polygon(d, c, R * 0.17, 6, 0, 1.8 * u)
    _polygon(d, c, R * 0.11, 3, -90, 1.8 * u)
    _polygon(d, c, R * 0.11, 3, 90, 1.8 * u)
    rr = R * 0.025
    d.ellipse((c - rr, c - rr, c + rr, c + rr), fill=255)
    for i in range(16):
        ang = i * 22.5
        d.line([_polar(c, R * 0.2, ang), _polar(c, R * 0.235, ang)], fill=255, width=int(1.6 * u))
    return img


def _draw_ring(S: int) -> Image.Image:
    """Collapsed state: a thin glowing ring with a few ticks."""
    img = Image.new("L", (S, S), 0)
    d = ImageDraw.Draw(img)
    c = S / 2.0
    R = S * 0.485
    u = S / 1024.0
    _circle(d, c, R * 0.97, 9 * u)
    _circle(d, c, R * 0.86, 3 * u)
    for i in range(24):
        ang = i * 15
        d.line([_polar(c, R * 0.86, ang), _polar(c, R * 0.95, ang)], fill=255, width=int(4 * u))
    return img


def _to_rgba(mask: Image.Image, size: int) -> Image.Image:
    mask = mask.resize((size, size), Image.LANCZOS)
    a = np.asarray(mask, dtype=np.float32) / 255.0
    # subtle inner halo baked into the texture for a softer neon line
    halo = np.asarray(mask.filter(ImageFilter.GaussianBlur(size / 512.0 * 2.5)),
                      dtype=np.float32) / 255.0
    alpha = np.clip(a + halo * 0.6, 0, 1)
    rgb = np.zeros((size, size, 3), np.float32)
    col = np.array(config.PRIMARY_GREEN_RGB, np.float32)
    white = np.array((235, 255, 220), np.float32)
    # hot near-white core on the brightest pixels, neon green elsewhere
    core = np.clip((a - 0.6) / 0.4, 0, 1)[..., None]
    rgb[:] = col * (1 - core * 0.55) + white * core * 0.55
    out = np.dstack([rgb, alpha * 255]).astype(np.uint8)
    return Image.fromarray(out, "RGBA")


def _load_logo_font(px: int):
    for cand in ("georgiab.ttf", "timesbd.ttf", "cambriab.ttf", str(config.FONT_PATH)):
        try:
            return ImageFont.truetype(cand, px)
        except Exception:
            continue
    return ImageFont.load_default()


def _draw_doom_logo(size: int) -> Image.Image:
    """Procedural 2x supersampled Doctor Doom crest: dark steel armor shield,
    arcane neon-green bezel, angular iron mask with glowing eyes, and bold
    beveled DOOM lettering."""
    S = size * SS
    c = S / 2.0
    R = S * 0.44
    u = S / 1024.0

    # --- 1. Dark armored shield + metallic radial shading -----------------
    yy, xx = np.mgrid[0:S, 0:S].astype(np.float32)
    dx, dy = (xx - c) / R, (yy - c) / R
    rad = np.sqrt(dx * dx + dy * dy)
    ang = np.arctan2(dy, dx)

    # Octagonal armor backing mask
    oct_pts = [_polar(c, R * 0.96, i * 45.0 + 22.5) for i in range(8)]
    shield_mask = Image.new("L", (S, S), 0)
    ImageDraw.Draw(shield_mask).polygon(oct_pts, fill=255)
    shield_m = np.asarray(shield_mask, np.float32) / 255.0

    # Radial steel/obsidian gradient + subtle anisotropic brushed-metal sheen
    sheen = 0.5 + 0.5 * np.cos(ang * 2.0 - 0.8)
    base_val = np.clip(0.18 - 0.10 * rad + 0.06 * sheen * (1.0 - np.clip(rad, 0, 1)), 0.03, 0.28)
    bg = np.zeros((S, S, 4), np.float32)
    bg[..., 0] = base_val * 0.65 * 255.0   # R
    bg[..., 1] = base_val * 1.15 * 255.0   # G (dark emerald-iron tint)
    bg[..., 2] = base_val * 0.70 * 255.0   # B
    bg[..., 3] = shield_m * 242.0
    canvas = Image.fromarray(np.clip(bg, 0, 255).astype(np.uint8), "RGBA")
    d = ImageDraw.Draw(canvas)

    # Concentric arcane armor rings & bezel rivets
    _circle(d, c, R * 0.85, 2.0 * u, fill=(40, 110, 45, 200))
    _circle(d, c, R * 0.74, 1.5 * u, fill=(65, 190, 60, 160))
    for i in range(72):
        a = i * 5.0
        r0 = R * (0.76 if i % 6 == 0 else 0.79)
        d.line([_polar(c, r0, a), _polar(c, R * 0.84, a)],
               fill=(90, 235, 70, 150 if i % 6 == 0 else 90),
               width=max(1, int((2.2 if i % 6 == 0 else 1.1) * u)))
    for i in range(8):
        x, y = _polar(c, R * 0.89, i * 45.0 + 22.5)
        rr = 5.5 * u
        d.ellipse((x - rr, y - rr, x + rr, y + rr), fill=(60, 85, 62, 255), outline=(124, 255, 60, 220), width=max(1, int(1.5 * u)))

    # Outer octagonal neon-green bevel lines
    oct_pts_in = [_polar(c, R * 0.915, i * 45.0 + 22.5) for i in range(8)]
    d.line(oct_pts + [oct_pts[0]], fill=(124, 255, 60, 255), width=max(2, int(4.5 * u)), joint="curve")
    d.line(oct_pts_in + [oct_pts_in[0]], fill=(57, 255, 20, 190), width=max(1, int(2.0 * u)), joint="curve")

    # --- 2. Stylized hooded & riveted steel mask silhouette ---------------
    def pt(nx, ny):
        return (c + nx * R * 0.86, c + (ny - 0.12) * R * 0.86)

    # Dark emerald hood draping around the faceplate (curved/faceted silhouette)
    hood_outer = [
        pt(0.0, -0.66), pt(0.18, -0.58), pt(0.34, -0.40), pt(0.46, -0.10),
        pt(0.47, 0.24), pt(0.32, 0.35), pt(-0.32, 0.35), pt(-0.47, 0.24),
        pt(-0.46, -0.10), pt(-0.34, -0.40), pt(-0.18, -0.58)
    ]
    d.polygon(hood_outer, fill=(14, 44, 16, 255), outline=(70, 175, 60, 210))
    # Hood inner shadow fold
    hood_inner = [
        pt(0.0, -0.53), pt(0.20, -0.40), pt(0.31, -0.12), pt(0.29, 0.24),
        pt(-0.29, 0.24), pt(-0.31, -0.12), pt(-0.20, -0.40)
    ]
    d.polygon(hood_inner, fill=(6, 12, 7, 255))

    # Left & right iron faceplate halves for crisp metallic bevel contrast
    face_left = [
        pt(0.0, -0.46), pt(-0.20, -0.34), pt(-0.25, -0.05),
        pt(-0.20, 0.19), pt(-0.08, 0.30), pt(0.0, 0.31)
    ]
    face_right = [
        pt(0.0, -0.46), pt(0.20, -0.34), pt(0.25, -0.05),
        pt(0.20, 0.19), pt(0.08, 0.30), pt(0.0, 0.31)
    ]
    d.polygon(face_left, fill=(66, 78, 68, 255))
    d.polygon(face_right, fill=(44, 54, 46, 255))

    # Cheek bevel facets & riveted brow line
    d.polygon([pt(-0.20, -0.34), pt(-0.25, -0.05), pt(-0.14, 0.04), pt(-0.08, -0.22)], fill=(84, 98, 86, 255))
    d.polygon([pt(0.20, -0.34), pt(0.25, -0.05), pt(0.14, 0.04), pt(0.08, -0.22)], fill=(54, 65, 56, 255))
    # Nose bridge & fierce brow ridge
    d.polygon([pt(0.0, -0.44), pt(0.042, -0.14), pt(0.030, 0.10), pt(0.0, 0.13), pt(-0.030, 0.10), pt(-0.042, -0.14)],
              fill=(104, 122, 106, 255))
    d.line([pt(-0.21, -0.23), pt(0.0, -0.13), pt(0.21, -0.23)], fill=(124, 255, 60, 185), width=max(1, int(2.2 * u)))
    # Vertical mouth grille vents
    for vx in (-0.11, -0.055, 0.0, 0.055, 0.11):
        d.line([pt(vx, 0.15), pt(vx * 0.85, 0.27)], fill=(10, 16, 11, 255), width=max(2, int(3.8 * u)))
    # Faceplate outer steel outline + rivets
    face_outline = [
        pt(0.0, -0.46), pt(0.20, -0.34), pt(0.25, -0.05), pt(0.20, 0.19),
        pt(0.08, 0.30), pt(0.0, 0.31), pt(-0.08, 0.30), pt(-0.20, 0.19),
        pt(-0.25, -0.05), pt(-0.20, -0.34)
    ]
    d.line(face_outline + [face_outline[0]], fill=(145, 195, 145, 230), width=max(1, int(2.4 * u)))
    for rx, ry in ((-0.15, -0.29), (0.15, -0.29), (-0.20, 0.04), (0.20, 0.04), (-0.13, 0.21), (0.13, 0.21)):
        px, py = pt(rx, ry)
        rr = 3.0 * u
        d.ellipse((px - rr, py - rr, px + rr, py + rr), fill=(155, 190, 155, 255))

    # Fierce narrow glowing neon-green eye slits
    eye_glow = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    ed = ImageDraw.Draw(eye_glow)
    for sign in (-1, 1):
        slit = [
            pt(sign * 0.052, -0.105),
            pt(sign * 0.192, -0.165),
            pt(sign * 0.168, -0.105),
            pt(sign * 0.072, -0.078),
        ]
        # dark eye socket
        d.polygon([pt(sign * 0.042, -0.120), pt(sign * 0.21, -0.185), pt(sign * 0.185, -0.085), pt(sign * 0.06, -0.062)],
                  fill=(5, 10, 6, 255))
        ed.polygon(slit, fill=(124, 255, 60, 255))
    eye_aura = eye_glow.filter(ImageFilter.GaussianBlur(10 * u))
    canvas = Image.alpha_composite(canvas, eye_aura)
    canvas = Image.alpha_composite(canvas, eye_glow)
    ed2 = ImageDraw.Draw(canvas)
    for sign in (-1, 1):
        core_slit = [
            pt(sign * 0.068, -0.105),
            pt(sign * 0.178, -0.152),
            pt(sign * 0.160, -0.112),
            pt(sign * 0.082, -0.088),
        ]
        ed2.polygon(core_slit, fill=(235, 255, 220, 255))

    # --- 3. Bold beveled DOOM banner across the lower crest ---------------
    d = ImageDraw.Draw(canvas)
    banner = [
        (c - R * 0.78, c + R * 0.22),
        (c + R * 0.78, c + R * 0.22),
        (c + R * 0.68, c + R * 0.54),
        (c - R * 0.68, c + R * 0.54),
    ]
    d.polygon(banner, fill=(8, 18, 9, 250))
    d.line(banner + [banner[0]], fill=(124, 255, 60, 240), width=max(2, int(3.2 * u)))

    word = "DOOM"
    px = int(146 * u)
    tracking = int(18 * u)
    font = _load_logo_font(px)
    advs = [font.getlength(ch) + tracking for ch in word[:-1]] + [font.getlength(word[-1])]
    tw = sum(advs)
    bb = font.getbbox(word)
    th = bb[3] - bb[1]
    tx0 = c - tw / 2.0
    ty0 = c + 0.375 * R - th / 2.0 - bb[1]

    txt_mask = Image.new("L", (S, S), 0)
    td = ImageDraw.Draw(txt_mask)
    x = tx0
    for ch in word:
        td.text((x, ty0), ch, font=font, fill=255)
        x += font.getlength(ch) + tracking

    # Neon green outer stroke around letters
    txt_glow = txt_mask.filter(ImageFilter.GaussianBlur(5.5 * u))
    tg_np = np.asarray(txt_glow, np.float32) / 255.0
    tg_rgba = np.zeros((S, S, 4), np.float32)
    tg_rgba[..., 0] = 60
    tg_rgba[..., 1] = 255
    tg_rgba[..., 2] = 60
    tg_rgba[..., 3] = np.clip(tg_np * 2.2, 0, 1) * 235.0
    canvas = Image.alpha_composite(canvas, Image.fromarray(tg_rgba.astype(np.uint8), "RGBA"))

    # Metallic vertical chrome-emerald gradient inside the letters
    tm_np = np.asarray(txt_mask, np.float32) / 255.0
    y_top, y_bot = c + 0.28 * R, c + 0.50 * R
    grad_t = np.clip((yy - y_top) / max(y_bot - y_top, 1.0), 0, 1)
    # Bright silver-green top -> mid olive steel -> bright rim reflection
    r_ch = 240 - 110 * grad_t + 35 * (grad_t ** 3)
    g_ch = 255 - 45 * grad_t + 20 * (grad_t ** 3)
    b_ch = 225 - 120 * grad_t + 35 * (grad_t ** 3)
    let_rgba = np.zeros((S, S, 4), np.float32)
    let_rgba[..., 0] = np.clip(r_ch, 0, 255)
    let_rgba[..., 1] = np.clip(g_ch, 0, 255)
    let_rgba[..., 2] = np.clip(b_ch, 0, 255)
    let_rgba[..., 3] = tm_np * 255.0
    canvas = Image.alpha_composite(canvas, Image.fromarray(let_rgba.astype(np.uint8), "RGBA"))

    return canvas.resize((size, size), Image.LANCZOS)


def generate(force: bool = False, size: int | None = None) -> tuple[Path, Path]:
    size = size or config.MANDALA_TEXTURE_SIZE
    config.MANDALA_PATH.parent.mkdir(parents=True, exist_ok=True)
    if force or not config.MANDALA_PATH.exists():
        _to_rgba(_draw_mandala(size * SS), size).save(config.MANDALA_PATH)
    if force or not config.RING_PATH.exists():
        _to_rgba(_draw_ring(size * SS), size).save(config.RING_PATH)
    return config.MANDALA_PATH, config.RING_PATH


def generate_doom_logo(force: bool = False, size: int | None = None) -> Path:
    size = size or config.MANDALA_TEXTURE_SIZE
    config.DOOM_LOGO_PATH.parent.mkdir(parents=True, exist_ok=True)
    if force or not config.DOOM_LOGO_PATH.exists():
        _draw_doom_logo(size).save(config.DOOM_LOGO_PATH)
    return config.DOOM_LOGO_PATH


def load_emission(path: Path) -> np.ndarray:
    """Load an RGBA texture as a premultiplied BGR uint8 emission map
    (black = no light), ready for additive blending."""
    rgba = np.asarray(Image.open(path).convert("RGBA"), dtype=np.float32)
    a = rgba[..., 3:4] / 255.0
    bgr = rgba[..., 2::-1] * a
    return np.clip(bgr, 0, 255).astype(np.uint8)


def load_logo_layers(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load an RGBA crest as (bgr_u8, alpha_f32_2d, emission_bgr_u8) so the
    dark iron crest composites opaquely while its bright green rims & eyes bloom."""
    rgba = np.asarray(Image.open(path).convert("RGBA"), dtype=np.float32)
    a = rgba[..., 3] / 255.0
    bgr = rgba[..., 2::-1]
    # Bright green / pale highlights feed the additive bloom pass
    bright = np.clip((bgr[..., 1] - 135.0) / 120.0, 0.0, 1.0) * a
    emission = np.clip(bgr * bright[..., None], 0, 255).astype(np.uint8)
    return np.clip(bgr, 0, 255).astype(np.uint8), a.astype(np.float32), emission


if __name__ == "__main__":
    m, r = generate(force=True)
    l = generate_doom_logo(force=True)
    print("generated", m, r, l)
