"""
Hand tracking with the MediaPipe Tasks HandLandmarker (VIDEO running mode),
plus per-hand temporal state: EMA smoothing of position / scale / rotation,
wrap-safe angle interpolation, fade-in / fade-out and identity assignment.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import cv2
import numpy as np

import config

WRIST, THUMB_MCP, THUMB_TIP, INDEX_MCP, INDEX_TIP, MIDDLE_MCP, RING_MCP, PINKY_MCP = 0, 2, 4, 5, 8, 9, 13, 17
FINGERTIPS = (8, 12, 16, 20)


@dataclass
class HandObservation:
    label: str            # "Left" / "Right" (user's real hand; input is mirrored)
    score: float
    pts: np.ndarray       # (21, 2) float32 pixel coordinates in output frame
    palm: np.ndarray      # (2,) landmark 9 in pixels
    size_px: float        # wrist -> middle MCP in pixels (clamped)
    openness: float       # 0 (fist) .. 1 (open palm)
    raw_openness: float   # unclamped ratio, for debugging / tuning
    roll_deg: float       # palm roll in image plane (0 = fingers up)


class HandTracker:
    """Thin wrapper around mediapipe.tasks.vision.HandLandmarker."""

    def __init__(self):
        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision

        if not config.MODEL_PATH.exists():
            raise FileNotFoundError(
                f"HandLandmarker model missing: {config.MODEL_PATH}\n"
                "Download: https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
                "hand_landmarker/float16/latest/hand_landmarker.task")
        self._mp = mp
        # Load as a buffer: avoids MediaPipe path issues with spaces / unicode.
        model_bytes = config.MODEL_PATH.read_bytes()
        base = mp_python.BaseOptions(model_asset_buffer=model_bytes,
                                     delegate=mp_python.BaseOptions.Delegate.CPU)
        opts = vision.HandLandmarkerOptions(
            base_options=base,
            running_mode=vision.RunningMode.VIDEO,
            num_hands=config.MAX_HANDS,
            min_hand_detection_confidence=config.HAND_DETECTION_CONFIDENCE,
            min_hand_presence_confidence=config.HAND_PRESENCE_CONFIDENCE,
            min_tracking_confidence=config.HAND_TRACKING_CONFIDENCE,
        )
        self._landmarker = vision.HandLandmarker.create_from_options(opts)
        self._t0 = time.perf_counter()
        self._last_ts = -1

    def _timestamp_ms(self) -> int:
        ts = int((time.perf_counter() - self._t0) * 1000)
        if ts <= self._last_ts:          # VIDEO mode demands strictly increasing
            ts = self._last_ts + 1
        self._last_ts = ts
        return ts

    def process(self, frame_bgr: np.ndarray) -> list[HandObservation]:
        h, w = frame_bgr.shape[:2]
        s = config.INFERENCE_SCALE
        inf = frame_bgr if s == 1.0 else cv2.resize(
            frame_bgr, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(inf, cv2.COLOR_BGR2RGB)
        image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
        res = self._landmarker.detect_for_video(image, self._timestamp_ms())

        out: list[HandObservation] = []
        for i, lms in enumerate(res.hand_landmarks or []):
            pts = np.array([(lm.x * w, lm.y * h) for lm in lms], np.float32)
            if not np.all(np.isfinite(pts)):
                continue
            cat = res.handedness[i][0] if res.handedness and i < len(res.handedness) else None
            label = cat.category_name if cat else ("Left" if i == 0 else "Right")
            score = float(cat.score) if cat else 1.0

            palm = pts[MIDDLE_MCP].copy()
            size_px = max(float(np.linalg.norm(pts[MIDDLE_MCP] - pts[WRIST])),
                          config.HAND_SIZE_MIN_PX)

            # Openness on metric world landmarks (invariant to palm rotation);
            # fall back to image coordinates if unavailable.
            if res.hand_world_landmarks and i < len(res.hand_world_landmarks):
                wl = np.array([(p.x, p.y, p.z) for p in res.hand_world_landmarks[i]], np.float32)
            else:
                wl = np.hstack([pts, np.zeros((21, 1), np.float32)])
            wsize = max(float(np.linalg.norm(wl[MIDDLE_MCP] - wl[WRIST])), 1e-4)
            tips = wl[list(FINGERTIPS)]
            ratio = float(np.max(np.linalg.norm(tips - wl[MIDDLE_MCP], axis=1))) / wsize
            op = (ratio - config.OPENNESS_CLOSED) / (config.OPENNESS_OPEN - config.OPENNESS_CLOSED)
            op = float(np.clip(op, 0.0, 1.0))

            v = pts[MIDDLE_MCP] - pts[WRIST]
            roll = math.degrees(math.atan2(v[1], v[0])) + 90.0

            out.append(HandObservation(label, score, pts, palm, size_px, op, ratio, roll))
        return out

    def close(self):
        try:
            self._landmarker.close()
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Temporal state
# ---------------------------------------------------------------------------

def lerp_angle(a: float, b: float, t: float) -> float:
    """Interpolate a -> b along the shortest arc (handles 359 -> 0)."""
    d = (b - a + 180.0) % 360.0 - 180.0
    return a + d * t


def smoothstep(e0: float, e1: float, x: float) -> float:
    t = min(max((x - e0) / (e1 - e0), 0.0), 1.0)
    return t * t * (3 - 2 * t)


@dataclass
class MandalaState:
    side: str                      # "Left" or "Right"
    direction: float               # +1 / -1 spin direction
    pos: np.ndarray = field(default_factory=lambda: np.zeros(2, np.float32))
    size: float = 0.0              # current diameter (px)
    openness: float = 0.0
    rot: float = 0.0               # smoothed displayed rotation (deg)
    spin: float = 0.0              # accumulated free spin (deg)
    alpha: float = 0.0             # fade 0..1
    detected: bool = False
    detected_prev: bool = False
    initialized: bool = False
    hand_size: float = 100.0
    last_seen: float = 0.0

    @property
    def visible(self) -> bool:
        return self.alpha > 0.003


class HandStateManager:
    """Maps raw detections to two persistent mandala slots and smooths them."""

    def __init__(self, frame_w: int):
        self.frame_w = frame_w
        self.slots = {
            "Left": MandalaState("Left", +1.0),
            "Right": MandalaState("Right", -1.0),
        }

    def _assign(self, obs: list[HandObservation]) -> dict[str, HandObservation]:
        L, R = self.slots["Left"], self.slots["Right"]
        if not obs:
            return {}
        if len(obs) == 1:
            o = obs[0]
            own = self.slots[o.label]
            other = self.slots["Right" if o.label == "Left" else "Left"]
            d_other = float(np.linalg.norm(other.pos - o.palm)) if other.initialized else np.inf
            d_own = float(np.linalg.norm(own.pos - o.palm)) if own.initialized else np.inf
            thresh = 2.5 * max(o.size_px, 40.0)
            # Handedness classifier can flicker; keep identity if the "other"
            # slot is live and clearly the owner of this detection.
            if other.initialized and other.visible and d_other < thresh:
                if (not own.visible) or d_other < d_own * 0.5:
                    return {other.side: o}
            return {o.label: o}
        a, b = obs[0], obs[1]
        if L.initialized and R.initialized and L.visible and R.visible:
            d_keep = np.linalg.norm(L.pos - a.palm) + np.linalg.norm(R.pos - b.palm)
            d_swap = np.linalg.norm(L.pos - b.palm) + np.linalg.norm(R.pos - a.palm)
            return {"Left": a, "Right": b} if d_keep <= d_swap else {"Left": b, "Right": a}
        if a.label != b.label:
            return {a.label: a, b.label: b}
        # both labelled the same: the hand further left on screen is "Left"
        # (mirrored view, so screen-left is the user's left hand)
        return {"Left": a, "Right": b} if a.palm[0] < b.palm[0] else {"Left": b, "Right": a}

    def update(self, obs: list[HandObservation], dt: float, now: float):
        assigned = self._assign(obs)
        s = float(np.clip(config.HAND_SMOOTHING, 0.0, 0.97))
        # frame-rate independent EMA: retention per 1/30 s
        keep = s ** (dt * 30.0) if dt > 0 else s
        for side, st in self.slots.items():
            o = assigned.get(side)
            st.detected = o is not None
            if o is not None:
                target_size = self._target_size(o)
                target_rot_extra = o.roll_deg * config.MANDALA_FOLLOW_HAND_ROLL
                snap = (not st.initialized or st.alpha < 0.05 or
                        np.linalg.norm(st.pos - o.palm) > config.MANDALA_SNAP_DISTANCE * self.frame_w
                        and not st.detected_prev)
                if snap:
                    st.pos = o.palm.copy()
                    st.size = target_size * 0.6
                    st.openness = o.openness
                    st.rot = st.spin + target_rot_extra
                    st.initialized = True
                else:
                    # relax smoothing during fast motion so the circle never lags far
                    speed = float(np.linalg.norm(o.palm - st.pos)) / max(o.size_px, 1.0)
                    k = keep * (1.0 - smoothstep(0.4, 2.0, speed) * 0.7)
                    st.pos = st.pos * k + o.palm * (1 - k)
                    st.size = st.size * keep + target_size * (1 - keep)
                    st.openness = st.openness * keep + o.openness * (1 - keep)
                st.hand_size = o.size_px
                st.last_seen = now
                spin_rate = config.MANDALA_SPIN_DEG_PER_SEC * (
                    config.MANDALA_SPIN_MIN_FACTOR + (1 - config.MANDALA_SPIN_MIN_FACTOR) * st.openness)
                st.spin += st.direction * spin_rate * dt
                target_rot = st.spin + target_rot_extra
                st.rot = lerp_angle(st.rot, target_rot, 1 - keep) % 360.0
                st.alpha = min(1.0, st.alpha + dt / max(config.MANDALA_FADE_IN_SEC, 1e-3))
            else:
                # keep spinning while fading so it doesn't look frozen
                st.spin += st.direction * config.MANDALA_SPIN_DEG_PER_SEC * 0.5 * dt
                st.rot = (st.rot + st.direction * config.MANDALA_SPIN_DEG_PER_SEC * 0.5 * dt) % 360.0
                st.alpha = max(0.0, st.alpha - dt / max(config.MANDALA_FADE_OUT_SEC, 1e-3))
            st.detected_prev = st.detected

    @staticmethod
    def _target_size(o: HandObservation) -> float:
        # ease-out so partially open hands already feel "alive"
        e = 1 - (1 - o.openness) ** 2
        d = config.MANDALA_BASE_SIZE + (config.MANDALA_MAX_SIZE - config.MANDALA_BASE_SIZE) * e
        if config.MANDALA_SCALE_WITH_HAND:
            d *= float(np.clip(o.size_px / config.MANDALA_REF_HAND_PX, 0.45, 2.2))
        lo, hi = config.MANDALA_SIZE_LIMITS
        return float(np.clip(d, lo, hi))


class DoomLogoGesture:
    """Two-hand gesture state machine: form an upright triangle/pyramid with
    index fingertips and thumbs touching to charge emerald energy, then spread
    both palms wide to unleash the DOOM emblem."""

    IDLE = "idle"
    CHARGING = "charging"
    ARMED = "armed"
    REVEALED = "revealed"

    def __init__(self, frame_w: int, frame_h: int):
        self.W = float(frame_w)
        self.H = float(frame_h)
        self.state = self.IDLE
        self.charge = 0.0
        self.triangle_pts: np.ndarray | None = None   # (3, 2) apex, L_base, R_base
        self.just_triggered = False
        self.reveal_t = 0.0
        self.logo_alpha = 0.0
        self.logo_scale = 0.0
        self.shockwave = 0.0
        self.logo_center = np.array([self.W * 0.5, self.H * 0.46], np.float32)
        self.palm_points: list[np.ndarray] = []
        self._armed_t = 0.0
        self._armed_palm_dist = 1.2
        self._fading = False

    def force_trigger(self):
        self.state = self.REVEALED
        self.just_triggered = True
        self.reveal_t = 0.0
        self.charge = 0.0
        self.logo_alpha = 1.0
        self.logo_scale = 0.2
        self.shockwave = 0.0
        self.logo_center = np.array([self.W * 0.5, self.H * 0.46], np.float32)
        self._fading = False

    def update(self, obs: list[HandObservation], dt: float, now: float):
        self.just_triggered = False
        self.palm_points = [o.palm.copy() for o in obs] if len(obs) == 2 else []

        is_pyramid = False
        is_spread = False
        tri_pts = None
        palm_dist = 0.0
        palm_mid = np.array([self.W * 0.5, self.H * 0.46], np.float32)

        if len(obs) == 2:
            a, b = obs[0], obs[1]
            L, R = (a, b) if a.palm[0] < b.palm[0] else (b, a)
            avg_sz = max(0.5 * (L.size_px + R.size_px), 25.0)
            idx_dist = float(np.linalg.norm(L.pts[INDEX_TIP] - R.pts[INDEX_TIP])) / avg_sz
            thm_dist = float(np.linalg.norm(L.pts[THUMB_TIP] - R.pts[THUMB_TIP])) / avg_sz
            palm_dist = float(np.linalg.norm(L.palm - R.palm)) / avg_sz
            apex = 0.5 * (L.pts[INDEX_TIP] + R.pts[INDEX_TIP])
            base_mid = 0.5 * (L.pts[THUMB_TIP] + R.pts[THUMB_TIP])
            palm_mid = 0.5 * (L.palm + R.palm)

            is_pyramid = (
                idx_dist < config.PYRAMID_INDEX_DIST
                and thm_dist < config.PYRAMID_THUMB_DIST
                and palm_dist < config.PYRAMID_PALM_MAX_DIST
                and (base_mid[1] - apex[1]) > 0.15 * avg_sz
            )
            if is_pyramid:
                tri_pts = np.array([apex, L.pts[THUMB_MCP], R.pts[THUMB_MCP]], np.float32)

            mean_op = 0.5 * (L.openness + R.openness)
            spread_thresh = max(config.PYRAMID_SPREAD_DIST, self._armed_palm_dist * 1.35)
            is_spread = (palm_dist >= spread_thresh) and (mean_op >= config.PYRAMID_SPREAD_OPENNESS)

        if self.state == self.IDLE:
            if is_pyramid:
                self.state = self.CHARGING
                self.charge = min(1.0, dt / max(config.PYRAMID_CHARGE_SEC, 1e-3))
                self.triangle_pts = tri_pts
                self._armed_palm_dist = palm_dist
            else:
                self.charge = max(0.0, self.charge - dt * 3.0)
                if self.charge <= 0.01:
                    self.triangle_pts = None

        elif self.state == self.CHARGING:
            if is_pyramid:
                self.charge = min(1.0, self.charge + dt / max(config.PYRAMID_CHARGE_SEC, 1e-3))
                if self.triangle_pts is None:
                    self.triangle_pts = tri_pts
                else:
                    self.triangle_pts = self.triangle_pts * 0.5 + tri_pts * 0.5
                self._armed_palm_dist = max(0.6, palm_dist)
            else:
                if self.charge >= 0.45:
                    self.state = self.ARMED
                    self._armed_t = 0.0
                    if is_spread:
                        self._enter_revealed(palm_mid)
                else:
                    self.charge = max(0.0, self.charge - dt * 2.5)
                    if self.charge <= 0.01:
                        self.state = self.IDLE
                        self.triangle_pts = None

        elif self.state == self.ARMED:
            self._armed_t += dt
            self.charge = max(0.35, self.charge - dt * 0.35)
            if is_pyramid:
                self.state = self.CHARGING
                self.triangle_pts = tri_pts
            elif is_spread:
                self._enter_revealed(palm_mid)
            elif self._armed_t > config.PYRAMID_RELEASE_WINDOW:
                self.state = self.IDLE
                self.charge = 0.0
                self.triangle_pts = None

        elif self.state == self.REVEALED:
            self.reveal_t += dt
            target_c = np.array([self.W * 0.5, self.H * 0.46], np.float32)
            if len(obs) == 2:
                target_c = target_c * 0.65 + palm_mid * 0.35
            keep = 0.85 ** (dt * 30.0) if dt > 0 else 0.85
            self.logo_center = self.logo_center * keep + target_c * (1.0 - keep)

            # Punch-in elastic scale: 0.15 -> 1.08 -> 1.0
            if self.reveal_t < 0.22:
                self.logo_scale = 0.15 + 0.93 * smoothstep(0.0, 0.22, self.reveal_t)
            elif self.reveal_t < 0.40:
                self.logo_scale = 1.08 - 0.08 * smoothstep(0.22, 0.40, self.reveal_t)
            else:
                self.logo_scale = 1.0
            self.shockwave = min(1.0, self.reveal_t / 0.65)

            # Allow re-triggering if user makes the pyramid again after 1.0 s
            if is_pyramid and self.reveal_t > 1.0:
                self.state = self.CHARGING
                self.charge = min(1.0, dt / max(config.PYRAMID_CHARGE_SEC, 1e-3))
                self.triangle_pts = tri_pts
                self._armed_palm_dist = palm_dist
                self.logo_alpha = 0.0
                return

            if not self._fading:
                self.logo_alpha = 1.0
                if self.reveal_t >= config.LOGO_MAX_HOLD_SEC:
                    self._fading = True
                elif self.reveal_t >= config.LOGO_MIN_HOLD_SEC and not is_spread:
                    self._fading = True
            else:
                self.logo_alpha = max(0.0, self.logo_alpha - dt / max(config.LOGO_FADE_OUT_SEC, 1e-3))
                if self.logo_alpha <= 0.002:
                    self.state = self.IDLE
                    self.logo_alpha = 0.0
                    self.logo_scale = 0.0

    def _enter_revealed(self, palm_mid: np.ndarray):
        self.state = self.REVEALED
        self.just_triggered = True
        self.reveal_t = 0.0
        self.charge = 0.0
        self.triangle_pts = None
        self.logo_alpha = 1.0
        self.logo_scale = 0.15
        self.shockwave = 0.0
        self._fading = False
        self.logo_center = (
            np.array([self.W * 0.5, self.H * 0.46], np.float32) * 0.65 + palm_mid * 0.35
        ).astype(np.float32)


