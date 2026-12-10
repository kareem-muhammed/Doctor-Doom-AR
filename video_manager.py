"""
Doom portal video: looping playback that only advances while the portal is
active (frozen otherwise), 16:9 centre-crop, portal colour grade, a
cross-faded seamless loop, codec-failure fallbacks, and the builder for the
clearly-labelled placeholder clip used until real footage is supplied.
"""
from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np

import config

LOOP_XFADE_FRAMES = 15


def _crop_16x9(frame: np.ndarray) -> np.ndarray:
    h, w = frame.shape[:2]
    target = config.DOOM_ASPECT
    if abs(w / h - target) < 0.01:
        return frame
    if w / h > target:
        nw = int(h * target)
        x0 = (w - nw) // 2
        return frame[:, x0:x0 + nw]
    nh = int(w / target)
    y0 = (h - nh) // 2
    return frame[y0:y0 + nh]


class DoomVideo:
    def __init__(self):
        self.W = config.DOOM_WORK_WIDTH
        self.H = int(round(self.W / config.DOOM_ASPECT))
        self._build_grade()
        self.cap = None
        self.frame: np.ndarray | None = None
        self.source: Path | None = None
        self.is_placeholder = False
        self._acc = 0.0
        self._idx = 0
        self._head: list[np.ndarray] = []   # first frames, for loop cross-fade

        candidates = []
        if config.DOOM_VIDEO_PATH.exists():
            candidates.append((config.DOOM_VIDEO_PATH, False))
        else:
            print(f"[warn] {config.DOOM_VIDEO_PATH.name} not found -> using labelled placeholder")
        if not config.DOOM_PLACEHOLDER_PATH.exists():
            try:
                build_placeholder(config.DOOM_PLACEHOLDER_PATH)
            except Exception as e:  # pragma: no cover
                print(f"[warn] could not build placeholder video: {e}")
        candidates.append((config.DOOM_PLACEHOLDER_PATH, True))

        for path, ph in candidates:
            if self._open(path):
                self.source, self.is_placeholder = path, ph
                break
            print(f"[warn] cannot decode {path} (missing or unsupported codec)")
        if self.cap is None:
            # last resort: generate placeholder frames in memory (no codec needed)
            print("[warn] falling back to in-memory placeholder frames")
            self._mem = [self._prepare(f) for f in placeholder_frames(n=90)]
            self.fps, self.count = 30.0, len(self._mem)
            self.frame = self._mem[0]
            self.is_placeholder = True

    # ------------------------------------------------------------------
    def _build_grade(self):
        yy, xx = np.mgrid[0:self.H, 0:self.W].astype(np.float32)
        d = np.sqrt(((xx - self.W / 2) / (self.W / 2)) ** 2 + ((yy - self.H / 2) / (self.H / 2)) ** 2)
        v = 1.0 - config.PORTAL_INNER_VIGNETTE * np.clip((d - 0.55) / 0.85, 0, 1) ** 1.5
        self._vig = cv2.merge([np.clip(v * 255, 0, 255).astype(np.uint8)] * 3)
        x = np.arange(256, dtype=np.float32)
        t = config.PORTAL_GREEN_GRADE
        lut = np.stack([x * (1 - t * 0.5), np.minimum(255, x * (1 + t * 0.3) + t * 18), x * (1 - t * 0.6)], -1)
        self._lut = np.clip(lut, 0, 255).astype(np.uint8).reshape(256, 1, 3)

    def _prepare(self, raw: np.ndarray) -> np.ndarray:
        f = cv2.resize(_crop_16x9(raw), (self.W, self.H), interpolation=cv2.INTER_AREA)
        f = cv2.LUT(f, self._lut)
        return cv2.multiply(f, self._vig, scale=1.0 / 255.0)

    def _open(self, path: Path) -> bool:
        if not path.exists():
            return False
        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            return False
        ok, raw = cap.read()
        if not ok or raw is None:
            cap.release()
            return False
        self.cap = cap
        self.fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        if not (1.0 < self.fps < 121.0):
            self.fps = 30.0
        self.count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        self.frame = self._prepare(raw)
        self._idx = 1
        self._head = [self.frame]
        return True

    # ------------------------------------------------------------------
    def _next_frame(self):
        if self.cap is None:
            self._idx = (self._idx + 1) % self.count
            self.frame = self._mem[self._idx]
            return
        xfade = self.count > LOOP_XFADE_FRAMES * 4
        ok, raw = self.cap.read()
        if not ok or raw is None or (xfade and self._idx >= self.count):
            # loop: jump past the head frames already blended into the tail
            start = LOOP_XFADE_FRAMES if (xfade and len(self._head) >= LOOP_XFADE_FRAMES) else 0
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, start)
            self._idx = start
            ok, raw = self.cap.read()
            if not ok or raw is None:
                return  # keep last frame rather than crash
        f = self._prepare(raw)
        if len(self._head) < LOOP_XFADE_FRAMES and self._idx < LOOP_XFADE_FRAMES:
            self._head.append(f)
        if xfade and len(self._head) >= LOOP_XFADE_FRAMES:
            j = self._idx - (self.count - LOOP_XFADE_FRAMES)
            if 0 <= j < LOOP_XFADE_FRAMES:
                w = (j + 1) / (LOOP_XFADE_FRAMES + 1)
                f = cv2.addWeighted(f, 1 - w, self._head[j], w, 0)
        self._idx += 1
        self.frame = f

    def update(self, dt: float, playing: bool):
        """Advance in real time only while playing; frozen otherwise."""
        if not playing:
            return
        self._acc += dt
        step = 1.0 / self.fps
        n = 0
        while self._acc >= step and n < 3:
            self._next_frame()
            self._acc -= step
            n += 1
        if self._acc > step:      # we fell far behind: drop the backlog
            self._acc = 0.0

    def release(self):
        if self.cap is not None:
            self.cap.release()


# ---------------------------------------------------------------------------
# Placeholder clip
# ---------------------------------------------------------------------------
PLACEHOLDER_IMAGE = config.ASSETS / "doom" / "placeholder_sorcerer.jpg"
# eye-slit centres in the placeholder image, as fractions of width/height
_EYES = ((0.452, 0.405), (0.548, 0.405))


def _tileable_noise(h, w, scale, rng):
    n = rng.random((max(2, h // scale), max(2, w // scale))).astype(np.float32)
    n = cv2.resize(n, (w, h), interpolation=cv2.INTER_CUBIC)
    # OpenCV 5 GaussianBlur disallows BORDER_WRAP directly; pad with BORDER_WRAP then crop.
    pad = max(16, int(math.ceil(scale * 0.6 * 3)))
    padded = cv2.copyMakeBorder(n, pad, pad, pad, pad, cv2.BORDER_WRAP)
    blurred = cv2.GaussianBlur(padded, (0, 0), scale * 0.6)
    n = blurred[pad:pad + h, pad:pad + w]
    n -= n.min()
    return n / max(n.max(), 1e-6)


def placeholder_frames(n: int = 180, w: int = 960, h: int = 540):
    """Seamlessly looping n-frame clip (all motion is periodic over n)."""
    rng = np.random.default_rng(3)
    img = cv2.imread(str(PLACEHOLDER_IMAGE)) if PLACEHOLDER_IMAGE.exists() else None
    if img is None:
        img = np.zeros((h, w, 3), np.uint8)
        img[:] = config.DARK_GREEN
        cv2.putText(img, "PLACEHOLDER", (w // 2 - 230, h // 2), cv2.FONT_HERSHEY_DUPLEX, 2.0,
                    config.PRIMARY_GREEN, 3, cv2.LINE_AA)
    src = cv2.resize(_crop_16x9(img), (w, h), interpolation=cv2.INTER_AREA).astype(np.float32)
    smoke = _tileable_noise(h, w, 48, rng)
    smoke2 = _tileable_noise(h, w, 96, rng)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    lower = np.clip((yy / h - 0.35) / 0.65, 0, 1)
    sides = np.clip(np.abs(xx / w - 0.5) * 2.2 - 0.35, 0, 1)
    smoke_mask = np.clip(lower * 0.7 + sides * 0.6, 0, 1)
    green = np.array(config.PRIMARY_GREEN, np.float32)
    n_emb = 70
    ex = rng.uniform(0, w, n_emb)
    ey = rng.uniform(0, h, n_emb)
    ek = rng.integers(1, 4, n_emb)              # integer cycles => loops
    es = rng.uniform(0.8, 2.2, n_emb)
    eph = rng.uniform(0, 2 * np.pi, n_emb)
    for i in range(n):
        p = i / n
        tau = 2 * np.pi * p
        z = 1.06 + 0.025 * math.sin(tau)
        dx, dy = 7 * math.sin(tau), 4 * math.sin(2 * tau)
        M = np.float32([[z, 0, (1 - z) * w / 2 + dx], [0, z, (1 - z) * h / 2 + dy]])
        f = cv2.warpAffine(src, M, (w, h), borderMode=cv2.BORDER_REFLECT)
        # flickering torch light
        flick = 0.93 + 0.05 * math.sin(3 * tau) + 0.03 * math.sin(7 * tau + 1.0)
        f *= flick
        # drifting emerald smoke (scrolls exactly one tile per loop)
        s1 = np.roll(smoke, int(p * w), axis=1)
        s2 = np.roll(smoke2, -int(p * w), axis=1)
        s = (s1 * 0.6 + s2 * 0.6) ** 2.0 * smoke_mask
        f += s[..., None] * green * 0.35
        # glowing eyes
        eye = 0.75 + 0.25 * math.sin(2 * tau) + 0.08 * math.sin(9 * tau)
        for (fx, fy) in _EYES:
            ex0 = (fx * w - w / 2) * z + w / 2 + dx
            ey0 = (fy * h - h / 2) * z + h / 2 + dy
            g = np.exp(-(((xx - ex0) / (w * 0.028)) ** 2 + ((yy - ey0) / (h * 0.013)) ** 2))
            halo = np.exp(-(((xx - ex0) / (w * 0.07)) ** 2 + ((yy - ey0) / (h * 0.05)) ** 2))
            f += (g * 230 * eye)[..., None] * np.array([0.75, 1.0, 0.7], np.float32)
            f += (halo * 70 * eye)[..., None] * green / 255.0
        frame = np.clip(f, 0, 255).astype(np.uint8)
        # embers rising (each completes an integer number of cycles per loop)
        for j in range(n_emb):
            y = (ey[j] - ek[j] * h * p) % h
            x = ex[j] + 12 * math.sin(tau * ek[j] + eph[j])
            a = 0.5 + 0.5 * math.sin(tau * ek[j] * 2 + eph[j])
            c = tuple(int(v * a) for v in (120, 255, 150))
            cv2.circle(frame, (int(x * 16), int(y * 16)), int(es[j] * 16), c, -1, cv2.LINE_AA, shift=4)
        # clear label so nobody mistakes this for real footage
        cv2.putText(frame, "PLACEHOLDER - add assets/doom/doom_loop.mp4", (16, h - 16),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (90, 160, 90), 1, cv2.LINE_AA)
        yield frame


def build_placeholder(path: Path, n: int = 180, fps: float = 30.0) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    w, h = 960, 540
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    if not vw.isOpened():
        raise RuntimeError("VideoWriter could not open mp4v encoder")
    for f in placeholder_frames(n, w, h):
        vw.write(f)
    vw.release()
    return path


if __name__ == "__main__":
    p = build_placeholder(config.DOOM_PLACEHOLDER_PATH)
    print("placeholder written:", p)
