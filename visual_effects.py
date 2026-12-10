"""
Rendering / compositing layer.

Pipeline per frame (all uint8 BGR, additive light kept in a separate
"emission" buffer so it can be bloomed once for the whole scene):

    webcam --grade--> base --portal--> base --captions--> base
    mandalas + sparks + portal edge  -->  emission
    output = base + emission + bloom(emission) * GLOW_STRENGTH
"""
from __future__ import annotations

import math

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter

import config
from hand_tracking import DoomLogoGesture, MandalaState, smoothstep
from mandala_generator import load_emission, load_logo_layers


# ---------------------------------------------------------------------------
# Colour grade + vignette
# ---------------------------------------------------------------------------
class Grader:
    def __init__(self, w: int, h: int):
        x = np.arange(256, dtype=np.float32) / 255.0
        c = config.GRADE_CONTRAST
        base = np.clip((x - 0.5) * c + 0.5, 0, 1) * config.GRADE_DARKEN
        t = config.GRADE_GREEN_TINT
        # lift green / pull red+blue a little in shadows & mids
        mids = np.sin(np.pi * np.clip(x, 0, 1)) * 0.5 + (1 - x) * 0.5
        b = base * (1 - t * 0.6 * mids)
        g = base * (1 + t * 0.5 * mids) + t * 0.05 * (1 - x)
        r = base * (1 - t * 0.8 * mids)
        lut = np.stack([b, g, r], axis=-1)
        self.lut = np.clip(lut * 255, 0, 255).astype(np.uint8).reshape(256, 1, 3)
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        d = np.sqrt(((xx - w / 2) / (w / 2)) ** 2 + ((yy - h / 2) / (h / 2)) ** 2) / math.sqrt(2)
        vig = 1.0 - config.VIGNETTE_STRENGTH * np.clip(d ** 2.2 * 1.6, 0, 1)
        self.vig = cv2.merge([np.clip(vig * 255, 0, 255).astype(np.uint8)] * 3)

    def apply(self, frame: np.ndarray, out: np.ndarray) -> np.ndarray:
        if not config.GRADE_ENABLED:
            out[:] = frame
            return out
        cv2.LUT(frame, self.lut, dst=out)
        cv2.multiply(out, self.vig, dst=out, scale=1.0 / 255.0)
        return out


# ---------------------------------------------------------------------------
# Bloom
# ---------------------------------------------------------------------------
class Bloom:
    def __init__(self, w: int, h: int):
        self.w, self.h = w, h
        self.q = (w // 4, h // 4)
        self.e = (w // 8, h // 8)

    def apply(self, emission: np.ndarray, out: np.ndarray):
        gs = config.GLOW_STRENGTH
        if gs <= 0:
            return
        small = cv2.resize(emission, self.q, interpolation=cv2.INTER_AREA)
        tight = cv2.GaussianBlur(small, (0, 0), config.GLOW_BLUR_RADIUS)
        tiny = cv2.resize(small, self.e, interpolation=cv2.INTER_AREA)
        wide = cv2.GaussianBlur(tiny, (0, 0), config.GLOW_WIDE_BLUR_RADIUS / 2.0)
        wide = cv2.resize(wide, self.q, interpolation=cv2.INTER_LINEAR)
        glow = cv2.addWeighted(tight, config.GLOW_TIGHT_GAIN * gs, wide, config.GLOW_WIDE_GAIN * gs, 0)
        glow = cv2.resize(glow, (self.w, self.h), interpolation=cv2.INTER_LINEAR)
        cv2.add(out, glow, dst=out)


# ---------------------------------------------------------------------------
# Mandalas
# ---------------------------------------------------------------------------
class _Sprite:
    """Mip-mapped emission texture for alias-free rotate+scale."""

    def __init__(self, emission: np.ndarray):
        self.levels = [emission]
        while self.levels[-1].shape[0] > 96:
            self.levels.append(cv2.pyrDown(self.levels[-1]))
        self.levels.reverse()  # smallest first

    def pick(self, diameter: float) -> np.ndarray:
        for lv in self.levels:
            if lv.shape[0] >= diameter * 0.95:
                return lv
        return self.levels[-1]


def _blit_rotated(dst: np.ndarray, tex: np.ndarray, cx: float, cy: float,
                  diameter: float, angle: float, gain: float):
    """Additively blit `tex` rotated/scaled, centred at (cx, cy)."""
    if gain <= 0.004 or diameter < 2:
        return
    H, W = dst.shape[:2]
    half = diameter * 0.5 + 2
    x0, y0 = int(max(0, math.floor(cx - half))), int(max(0, math.floor(cy - half)))
    x1, y1 = int(min(W, math.ceil(cx + half))), int(min(H, math.ceil(cy + half)))
    if x1 <= x0 or y1 <= y0:
        return
    L = tex.shape[0]
    M = cv2.getRotationMatrix2D((L / 2.0, L / 2.0), angle, diameter / L)
    M[0, 2] += cx - L / 2.0 - x0
    M[1, 2] += cy - L / 2.0 - y0
    warped = cv2.warpAffine(tex, M, (x1 - x0, y1 - y0), flags=cv2.INTER_LINEAR,
                            borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    roi = dst[y0:y1, x0:x1]
    cv2.addWeighted(roi, 1.0, warped, float(gain), 0, dst=roi)


class Sparks:
    """Tiny embers flung tangentially off the mandala rim."""

    def __init__(self, n: int = 360):
        self.pos = np.zeros((n, 2), np.float32)
        self.vel = np.zeros((n, 2), np.float32)
        self.life = np.zeros(n, np.float32)
        self.maxlife = np.ones(n, np.float32)
        self.size = np.ones(n, np.float32)
        self.rng = np.random.default_rng(7)
        self._acc = {}

    def emit(self, key: str, cx, cy, radius, direction, rate, dt):
        self._acc[key] = self._acc.get(key, 0.0) + rate * dt
        k = int(self._acc[key])
        if k <= 0:
            return
        self._acc[key] -= k
        free = np.flatnonzero(self.life <= 0)[:k]
        if free.size == 0:
            return
        m = free.size
        ang = self.rng.uniform(0, 2 * np.pi, m)
        r = radius * self.rng.uniform(0.85, 1.0, m)
        self.pos[free, 0] = cx + np.cos(ang) * r
        self.pos[free, 1] = cy + np.sin(ang) * r
        tang = np.stack([-np.sin(ang), np.cos(ang)], 1) * direction
        outward = np.stack([np.cos(ang), np.sin(ang)], 1)
        spd = radius * self.rng.uniform(0.6, 1.6, (m, 1))
        self.vel[free] = tang * spd + outward * spd * 0.35
        self.maxlife[free] = self.rng.uniform(0.35, 0.9, m)
        self.life[free] = self.maxlife[free]
        self.size[free] = self.rng.uniform(1.0, 2.6, m)

    def update_draw(self, emission: np.ndarray, dt: float):
        alive = self.life > 0
        if not alive.any():
            return
        self.pos[alive] += self.vel[alive] * dt
        self.vel[alive] *= (1.0 - 1.8 * dt)
        self.vel[alive, 1] -= 25 * dt   # embers drift upward
        self.life[alive] -= dt
        H, W = emission.shape[:2]
        col = np.array(config.PRIMARY_GREEN, np.float32)
        for i in np.flatnonzero(self.life > 0):
            x, y = self.pos[i]
            if not (0 <= x < W and 0 <= y < H):
                self.life[i] = 0
                continue
            f = float(self.life[i] / self.maxlife[i])
            c = tuple(int(v) for v in (col * f + 60 * f))
            cv2.circle(emission, (int(x * 16), int(y * 16)), int(self.size[i] * 16), c, -1,
                       cv2.LINE_AA, shift=4)


class MandalaRenderer:
    def __init__(self, mandala_path, ring_path):
        self.mandala = _Sprite(load_emission(mandala_path))
        self.ring = _Sprite(load_emission(ring_path))
        # soft radial palm light sprite
        n = 256
        yy, xx = np.mgrid[0:n, 0:n].astype(np.float32)
        d = np.sqrt((xx - n / 2) ** 2 + (yy - n / 2) ** 2) / (n / 2)
        g = np.exp(-(d ** 2) * 4.0) * (d < 1)
        light = np.dstack([g * c for c in config.PRIMARY_GREEN]).astype(np.float32)
        self.light = _Sprite(np.clip(light, 0, 255).astype(np.uint8))
        self.sparks = Sparks()

    def render(self, emission: np.ndarray, states: list[MandalaState], t: float, dt: float):
        for st in states:
            if st.visible:
                cx, cy = float(st.pos[0]), float(st.pos[1])
                D = st.size
                a = st.alpha
                op = st.openness
                w_m = smoothstep(0.12, 0.6, op)        # full spell circle
                w_r = 1.0 - smoothstep(0.35, 0.8, op)  # collapsed thin ring
                pulse = 1.0 + 0.06 * math.sin(t * 4.0 + (0 if st.side == "Left" else 1.7))
                I = config.MANDALA_INTENSITY * a * pulse
                if config.PALM_LIGHT_STRENGTH > 0:
                    _blit_rotated(emission, self.light.pick(D * 1.4), cx, cy, D * 1.4, 0,
                                  config.PALM_LIGHT_STRENGTH * a * (0.5 + 0.5 * op))
                _blit_rotated(emission, self.ring.pick(D), cx, cy, D, -st.rot * 0.5, I * w_r)
                # counter-rotating inner copy adds depth to the open mandala
                if w_m > 0.01:
                    _blit_rotated(emission, self.mandala.pick(D), cx, cy, D, st.rot, I * w_m)
                    _blit_rotated(emission, self.mandala.pick(D * 0.5), cx, cy, D * 0.5,
                                  -st.rot * 1.6, I * w_m * config.MANDALA_INNER_FACTOR)
                self.sparks.emit(st.side, cx, cy, D * 0.48, st.direction,
                                 rate=70 * op * a, dt=dt)
        self.sparks.update_draw(emission, dt)


# ---------------------------------------------------------------------------
# Portal compositing
# ---------------------------------------------------------------------------
class PortalRenderer:
    def __init__(self):
        k = max(3, config.PORTAL_GLOW_DILATE | 1)
        self.kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        self.col = np.array(config.PRIMARY_GREEN, np.float32)
        x = np.arange(256, dtype=np.float32)
        self.glow_lut = np.clip(np.stack([x * c / 255.0 for c in config.PRIMARY_GREEN], -1),
                                0, 255).astype(np.uint8).reshape(256, 1, 3)

    def render(self, base: np.ndarray, emission: np.ndarray, corners: np.ndarray,
               video_frame: np.ndarray, opacity: float, t: float):
        if opacity <= 0.003 or corners is None or video_frame is None:
            return
        H, W = base.shape[:2]
        c = corners.astype(np.float32)
        ctr = c.mean(axis=0)
        c = ctr + (c - ctr) * config.PORTAL_EXPAND
        margin = config.PORTAL_GLOW_DILATE + config.PORTAL_GLOW_BLUR * 2
        x0 = int(max(0, math.floor(c[:, 0].min()) - margin))
        y0 = int(max(0, math.floor(c[:, 1].min()) - margin))
        x1 = int(min(W, math.ceil(c[:, 0].max()) + margin))
        y1 = int(min(H, math.ceil(c[:, 1].max()) + margin))
        if x1 - x0 < 4 or y1 - y0 < 4:
            return
        bw, bh = x1 - x0, y1 - y0
        dst = c - np.array([x0, y0], np.float32)

        vh, vw = video_frame.shape[:2]
        src = np.array([[0, 0], [vw - 1, 0], [vw - 1, vh - 1], [0, vh - 1]], np.float32)
        Hm = cv2.getPerspectiveTransform(src, dst)
        warped = cv2.warpPerspective(video_frame, Hm, (bw, bh), flags=cv2.INTER_LINEAR,
                                     borderMode=cv2.BORDER_CONSTANT)

        mask = np.zeros((bh, bw), np.uint8)
        cv2.fillConvexPoly(mask, np.round(dst * 16).astype(np.int32), 255, cv2.LINE_AA, shift=4)

        roi = base[y0:y1, x0:x1]
        if opacity >= 0.995:
            cv2.copyTo(warped, mask, roi)
        else:
            w1 = mask.astype(np.float32) * (opacity / 255.0)
            cv2.blendLinear(warped, roi, w1, 1.0 - w1, dst=roi)

        # --- neon border: outer band, two downsampled blur intensities, sharp edge ----
        gs = config.GLOW_STRENGTH
        flash = 1.0 + 1.8 * (1.0 - opacity) * (opacity > 0.02)
        pulse = 1.0 + 0.12 * math.sin(t * 3.1)
        gain = opacity * gs * pulse * flash

        band = cv2.subtract(cv2.dilate(mask, self.kernel), mask)
        inner = cv2.subtract(mask, cv2.erode(mask, self.kernel))
        half = (max(2, bw // 2), max(2, bh // 2))
        quarter = (max(2, bw // 4), max(2, bh // 4))

        b_half = cv2.resize(band, half, interpolation=cv2.INTER_AREA)
        i_half = cv2.resize(inner, half, interpolation=cv2.INTER_AREA)
        g1 = cv2.GaussianBlur(b_half, (0, 0), max(1.0, config.PORTAL_GLOW_BLUR * 0.125))
        g3 = cv2.GaussianBlur(i_half, (0, 0), max(1.0, config.PORTAL_GLOW_BLUR * 0.2))
        g13 = cv2.resize(cv2.addWeighted(g1, 0.9, g3, 0.35, 0), (bw, bh), interpolation=cv2.INTER_LINEAR)

        b_q = cv2.resize(b_half, quarter, interpolation=cv2.INTER_AREA)
        g2 = cv2.GaussianBlur(b_q, (0, 0), max(1.0, config.PORTAL_GLOW_BLUR * 0.25))
        g2 = cv2.resize(g2, (bw, bh), interpolation=cv2.INTER_LINEAR)

        glow_u8 = cv2.addWeighted(g13, gain, g2, 0.7 * gain, 0)
        glow_bgr = cv2.LUT(cv2.cvtColor(glow_u8, cv2.COLOR_GRAY2BGR), self.glow_lut)
        eroi = emission[y0:y1, x0:x1]
        cv2.add(eroi, glow_bgr, dst=eroi)
        edge_col = tuple(int(min(255, v * opacity * flash)) for v in (170, 255, 190))
        cv2.polylines(eroi, [np.round(dst * 16).astype(np.int32)], True, edge_col,
                      config.PORTAL_EDGE_THICKNESS, cv2.LINE_AA, shift=4)


# ---------------------------------------------------------------------------
# Captions
# ---------------------------------------------------------------------------
def _load_caption_font(font_path, px: int, style: str):
    candidates = []
    if style == "title":
        candidates.extend(["georgiab.ttf", "timesbd.ttf", "cambriab.ttf", str(font_path)])
    else:
        # Bold handwritten script reads far better over live webcam backgrounds
        candidates.extend(["segoescb.ttf", "Gabriola.ttf", "segoesc.ttf", str(font_path), "georgiai.ttf", "arial.ttf"])
    for cand in candidates:
        try:
            return ImageFont.truetype(cand, px)
        except Exception:
            continue
    return ImageFont.load_default()


class _CaptionSprite:
    def __init__(self, text: str, px: int, font_path, style: str = "script", tracking: int = 0):
        font = _load_caption_font(font_path, px, style)
        stroke = 1 if style == "script" else max(1, int(config.CAPTION_STROKE_PX * 0.5))
        if tracking > 0 and len(text) > 1:
            advs = [font.getlength(ch) + tracking for ch in text[:-1]] + [font.getlength(text[-1])]
            text_w = int(math.ceil(sum(advs)))
            bb_all = font.getbbox(text, stroke_width=stroke)
            text_h = bb_all[3] - bb_all[1]
            top_off = bb_all[1]
        else:
            bb_all = font.getbbox(text, stroke_width=stroke)
            text_w = bb_all[2] - bb_all[0]
            text_h = bb_all[3] - bb_all[1]
            top_off = bb_all[1]

        pad = int(px * 0.45) + config.CAPTION_GLOW_RADIUS * 3 + config.CAPTION_SHADOW_BLUR * 2
        w = text_w + pad * 2
        h = text_h + pad * 2
        core = Image.new("L", (w, h), 0)
        draw = ImageDraw.Draw(core)
        if tracking > 0 and len(text) > 1:
            x = float(pad)
            for ch in text:
                draw.text((x, pad - top_off), ch, font=font, fill=255, stroke_width=stroke, stroke_fill=255)
                x += font.getlength(ch) + tracking
        else:
            draw.text((pad - bb_all[0], pad - top_off), text, font=font, fill=255,
                      stroke_width=stroke, stroke_fill=255)

        core_np = np.asarray(core, np.uint8)
        # Soft dark drop-shadow / halo backing so text stands out on bright rooms
        k = max(5, (config.CAPTION_STROKE_PX * 2 + 1) | 1)
        dil = cv2.dilate(core_np, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
        sh = cv2.GaussianBlur(dil, (0, 0), max(2.0, config.CAPTION_SHADOW_BLUR * (px / 100.0)))
        self.shadow = (sh.astype(np.float32) / 255.0) * config.CAPTION_SHADOW_ALPHA

        glow_r = config.CAPTION_GLOW_RADIUS * (px / 100.0)
        glow = core.filter(ImageFilter.GaussianBlur(glow_r))
        glow2 = core.filter(ImageFilter.GaussianBlur(glow_r * 3))
        self.core = core_np.astype(np.float32) / 255.0
        g = np.asarray(glow, np.float32) / 255.0 * 1.3 + np.asarray(glow2, np.float32) / 255.0 * 0.9
        g = np.clip(g, 0, 1.4)

        core_col = np.array(config.CAPTION_COLOR_RGB[::-1], np.float32)
        glow_col = np.array(config.CAPTION_GLOW_RGB[::-1], np.float32)
        self.core_bgr = np.broadcast_to(core_col.astype(np.uint8), (h, w, 3)).copy()
        self.zero_bgr = np.zeros((h, w, 3), np.uint8)
        self.glow_bgr = np.clip(g[..., None] * glow_col, 0, 255).astype(np.uint8)
        self.w, self.h = w, h
        cols = np.flatnonzero(self.core.max(axis=0) > 0.05)
        self.ink0, self.ink1 = (int(cols[0]), int(cols[-1])) if cols.size else (0, w)
        self._xs = np.arange(w, dtype=np.float32)


class CaptionRenderer:
    def __init__(self, frame_w: int, frame_h: int):
        self.W, self.H = frame_w, frame_h
        if not config.FONT_PATH.exists():
            print(f"[warn] font missing at {config.FONT_PATH}; using a system fallback")
        self.items = [
            (item[0], item[1], _CaptionSprite(
                item[2], item[3], config.FONT_PATH,
                item[4] if len(item) > 4 else "script",
                item[5] if len(item) > 5 else 0))
            for item in config.CAPTIONS
        ]

    def render(self, base: np.ndarray, t: float, dim: float = 0.0):
        dim_scale = max(0.0, 1.0 - float(dim) * 0.90)
        if dim_scale <= 0.01:
            return
        for start, end, sp in self.items:
            if t < start or (end is not None and t > end):
                continue
            fin = smoothstep(0, config.CAPTION_FADE_IN_SEC, t - start)
            fout = 1.0 if end is None else smoothstep(0, config.CAPTION_FADE_OUT_SEC, end - t)
            a = fin * fout * dim_scale
            if a <= 0.003:
                continue

            cx = self.W // 2
            cy = int(self.H * config.CAPTION_Y_FRAC)
            x0, y0 = cx - sp.w // 2, cy - sp.h // 2
            sx0, sy0 = max(0, -x0), max(0, -y0)
            x0c, y0c = max(0, x0), max(0, y0)
            x1c, y1c = min(self.W, x0 + sp.w), min(self.H, y0 + sp.h)
            if x1c <= x0c or y1c <= y0c:
                continue
            sx1, sy1 = sx0 + (x1c - x0c), sy0 + (y1c - y0c)

            prog = smoothstep(0, config.CAPTION_WRITE_ON_SEC, t - start)
            breathe = 1.0 + (0.08 * math.sin(t * 2.2) if end is None else 0.0)
            roi = base[y0c:y1c, x0c:x1c]

            core_sl = sp.core[sy0:sy1, sx0:sx1]
            sh_sl = sp.shadow[sy0:sy1, sx0:sx1]
            if prog < 1.0:
                feather = max(20.0, (sp.ink1 - sp.ink0) * 0.18)
                reveal_x = sp.ink0 - feather + prog * (sp.ink1 - sp.ink0 + 2 * feather)
                wipe = np.clip((reveal_x - sp._xs[sx0:sx1]) / feather, 0, 1)[None, :]
                w_sh = sh_sl * (wipe * a)
                w_core = core_sl * (wipe * a)
                glow_crop = sp.glow_bgr[sy0:sy1, sx0:sx1]
                glow_scaled = (glow_crop * (wipe[..., None] * (a * config.GLOW_STRENGTH * 0.55 * breathe))).astype(np.uint8)
                cv2.blendLinear(sp.zero_bgr[sy0:sy1, sx0:sx1], roi, w_sh, 1.0 - w_sh, dst=roi)
                cv2.blendLinear(sp.core_bgr[sy0:sy1, sx0:sx1], roi, w_core, 1.0 - w_core, dst=roi)
                cv2.add(roi, glow_scaled, dst=roi)
            else:
                w_sh = sh_sl * a if a < 0.995 else sh_sl
                w_core = core_sl * a if a < 0.995 else core_sl
                cv2.blendLinear(sp.zero_bgr[sy0:sy1, sx0:sx1], roi, w_sh, 1.0 - w_sh, dst=roi)
                cv2.blendLinear(sp.core_bgr[sy0:sy1, sx0:sx1], roi, w_core, 1.0 - w_core, dst=roi)
                glow_gain = a * config.GLOW_STRENGTH * 0.55 * breathe
                if glow_gain > 0.01:
                    cv2.addWeighted(roi, 1.0, sp.glow_bgr[sy0:sy1, sx0:sx1], glow_gain, 0, dst=roi)


# ---------------------------------------------------------------------------
# Pyramid charge + DOOM Logo Crest
# ---------------------------------------------------------------------------
class DoomLogoRenderer:
    def __init__(self, logo_path, mandala_path, frame_w: int, frame_h: int):
        self.W, self.H = frame_w, frame_h
        bgr, alpha, em = load_logo_layers(logo_path)
        self.logo_bgr = bgr
        self.logo_alpha = alpha
        self.logo_em = em
        self.halo = _Sprite(load_emission(mandala_path))
        self.sparks = Sparks(240)

    def _draw_arc(self, emission: np.ndarray, p0: np.ndarray, p1: np.ndarray,
                  rng: np.random.Generator, alpha: float):
        segs = 8
        pts = [p0]
        d = p1 - p0
        length = float(np.linalg.norm(d))
        if length < 10:
            return
        perp = np.array([-d[1], d[0]], np.float32) / length
        for i in range(1, segs):
            t = i / segs
            jitter = rng.normal(0.0, length * 0.045)
            pts.append(p0 + d * t + perp * jitter)
        pts.append(p1)
        arr = np.round(np.array(pts) * 16).astype(np.int32)
        col_g = tuple(int(v * alpha) for v in config.PRIMARY_GREEN)
        col_w = tuple(int(v * alpha) for v in (210, 255, 225))
        cv2.polylines(emission, [arr], False, col_g, 5, cv2.LINE_AA, shift=4)
        cv2.polylines(emission, [arr], False, col_w, 2, cv2.LINE_AA, shift=4)

    def render(self, base: np.ndarray, emission: np.ndarray, g: DoomLogoGesture, t: float, dt: float):
        # 1. Pyramid charging triangle between fingers
        if g.triangle_pts is not None and g.charge > 0.02:
            pts = g.triangle_pts
            c = min(1.0, g.charge)
            pulse = 0.8 + 0.2 * math.sin(t * 14.0)
            gain = c * pulse
            tri = np.round(pts * 16).astype(np.int32)
            col_g = tuple(int(v * gain) for v in config.PRIMARY_GREEN)
            col_w = tuple(int(v * gain) for v in (210, 255, 220))
            cv2.polylines(emission, [tri], True, col_g, 6, cv2.LINE_AA, shift=4)
            cv2.polylines(emission, [tri], True, col_w, 2, cv2.LINE_AA, shift=4)
            # Inner inverted mystic triangle
            mids = np.array([
                0.5 * (pts[0] + pts[1]),
                0.5 * (pts[1] + pts[2]),
                0.5 * (pts[2] + pts[0]),
            ], np.float32)
            cv2.polylines(emission, [np.round(mids * 16).astype(np.int32)], True,
                          col_g, 2, cv2.LINE_AA, shift=4)
            for vx, vy in pts:
                r = int((4 + 8 * c) * 16)
                cv2.circle(emission, (int(vx * 16), int(vy * 16)), r, col_w, -1, cv2.LINE_AA, shift=4)
            self.sparks.emit("tri", float(pts[:, 0].mean()), float(pts[:, 1].mean()),
                             max(20.0, float(np.linalg.norm(pts[1] - pts[2])) * 0.45),
                             1.0, rate=45.0 * c, dt=dt)

        # 2. Unleashed DOOM crest
        if g.logo_alpha > 0.003 and g.logo_scale > 0.02:
            a = g.logo_alpha
            D = max(32, int(round(self.H * config.LOGO_SIZE_FRAC * g.logo_scale)))
            cx, cy = float(g.logo_center[0]), float(g.logo_center[1])

            if g.just_triggered:
                self.sparks.emit("burst", cx, cy, D * 0.35, 1.0, rate=1500.0, dt=1 / 30.0)

            # Expanding shockwave ring
            if 0.0 < g.shockwave < 1.0:
                sw = g.shockwave
                sr = max(4, int(round((D * 0.35 + sw * self.H * 0.55) * 16)))
                sw_a = (1.0 - sw) ** 1.4
                c1 = tuple(int(v * sw_a) for v in config.PRIMARY_GREEN)
                c2 = tuple(int(v * sw_a) for v in (225, 255, 235))
                cv2.circle(emission, (int(cx * 16), int(cy * 16)), sr, c1, max(2, int(10 * (1 - sw))), cv2.LINE_AA, shift=4)
                cv2.circle(emission, (int(cx * 16), int(cy * 16)), sr, c2, 2, cv2.LINE_AA, shift=4)

            # Counter-rotating mystic halo *behind* the crest (on base before crest alpha-blend)
            _blit_rotated(base, self.halo.pick(D * 1.15), cx, cy, D * 1.15,
                          t * 28.0, 0.42 * a)

            # Energy arcs from both spread palms to the crest
            if len(g.palm_points) == 2:
                rng = np.random.default_rng(int(t * 24) + 101)
                for p in g.palm_points:
                    v = np.array([cx, cy], np.float32) - p
                    dist = float(np.linalg.norm(v))
                    if dist > D * 0.42:
                        target = p + v * ((dist - D * 0.38) / dist)
                        self._draw_arc(emission, p, target, rng, 0.75 * a)

            # Alpha-composite the dark iron crest onto base + emission highlights
            x0 = int(round(cx - D / 2))
            y0 = int(round(cy - D / 2))
            x1, y1 = x0 + D, y0 + D
            cx0, cy0 = max(0, x0), max(0, y0)
            cx1, cy1 = min(self.W, x1), min(self.H, y1)
            if cx1 > cx0 and cy1 > cy0:
                interp = cv2.INTER_AREA if D < self.logo_bgr.shape[0] else cv2.INTER_LINEAR
                bgr_s = cv2.resize(self.logo_bgr, (D, D), interpolation=interp)
                alp_s = cv2.resize(self.logo_alpha, (D, D), interpolation=interp)
                em_s = cv2.resize(self.logo_em, (D, D), interpolation=interp)

                sx0, sy0 = cx0 - x0, cy0 - y0
                sx1, sy1 = sx0 + (cx1 - cx0), sy0 + (cy1 - cy0)
                roi = base[cy0:cy1, cx0:cx1]
                w1 = alp_s[sy0:sy1, sx0:sx1] * a
                cv2.blendLinear(bgr_s[sy0:sy1, sx0:sx1], roi, w1, 1.0 - w1, dst=roi)

                eroi = emission[cy0:cy1, cx0:cx1]
                cv2.addWeighted(eroi, 1.0, em_s[sy0:sy1, sx0:sx1], float(a * config.GLOW_STRENGTH), 0, dst=eroi)

        self.sparks.update_draw(emission, dt)
