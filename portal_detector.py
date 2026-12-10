"""
Green-card portal detection (HSV segmentation -> largest valid quadrilateral)
and temporal stabilisation (corner matching, adaptive EMA, jump rejection,
fade in / out with last-known geometry).
"""
from __future__ import annotations

import cv2
import numpy as np

import config


def order_corners(pts: np.ndarray) -> np.ndarray:
    """Return 4 points ordered TL, TR, BR, BL (clockwise on screen).
    Robust to perspective and rotation: sort by angle around the centroid,
    then start from the point with the smallest x+y."""
    pts = np.asarray(pts, np.float32).reshape(4, 2)
    c = pts.mean(axis=0)
    ang = np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0])
    pts = pts[np.argsort(ang)]                  # clockwise in image coords (y down)
    start = int(np.argmin(pts[:, 0] + pts[:, 1]))
    return np.roll(pts, -start, axis=0)


def match_cyclic(new: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """Cyclically shift `new` so each corner lines up with the closest corner
    of `ref` (prevents corner swapping as the card rotates past 45 deg)."""
    best, best_d = new, np.inf
    for k in range(4):
        cand = np.roll(new, -k, axis=0)
        d = float(np.sum(np.linalg.norm(cand - ref, axis=1)))
        if d < best_d:
            best, best_d = cand, d
    return best


def quad_area(q: np.ndarray) -> float:
    return float(abs(cv2.contourArea(q.astype(np.float32))))


class CardDetector:
    def __init__(self, frame_w: int, frame_h: int):
        self.W, self.H = frame_w, frame_h
        self.s = float(config.CARD_DETECT_SCALE)
        self.sw, self.sh = int(frame_w * self.s), int(frame_h * self.s)
        k = config.CARD_MORPH_KERNEL
        self.k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        self.k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k * 2 + 1, k * 2 + 1))
        self.lower = np.array(config.CARD_HSV_LOWER, np.uint8)
        self.upper = np.array(config.CARD_HSV_UPPER, np.uint8)
        self.last_mask = None

    def detect(self, frame_bgr: np.ndarray) -> np.ndarray | None:
        small = cv2.resize(frame_bgr, (self.sw, self.sh), interpolation=cv2.INTER_AREA)
        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, self.lower, self.upper)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self.k_open)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self.k_close)
        self.last_mask = mask
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return None
        s2 = self.s * self.s
        min_area = config.CARD_MIN_AREA * s2
        max_area = config.CARD_MAX_AREA_FRAC * self.sw * self.sh
        cands = [c for c in contours if min_area <= cv2.contourArea(c) <= max_area]
        cands.sort(key=cv2.contourArea, reverse=True)
        for cnt in cands:
            area = cv2.contourArea(cnt)
            hull = cv2.convexHull(cnt)
            hull_area = cv2.contourArea(hull)
            if hull_area <= 0 or area / hull_area < config.CARD_MIN_SOLIDITY:
                continue
            peri = cv2.arcLength(hull, True)
            quad = None
            eps_list = sorted(set((config.CARD_APPROX_EPSILON,) + tuple(config.CARD_EPSILON_SEARCH)))
            for eps in eps_list:
                approx = cv2.approxPolyDP(hull, eps * peri, True)
                if len(approx) == 4 and cv2.isContourConvex(approx):
                    quad = approx.reshape(4, 2).astype(np.float32)
                    break
            if quad is None:
                continue
            # the quad must explain most of the blob (rejects odd shapes)
            if quad_area(quad) < 0.75 * hull_area:
                continue
            q = order_corners(quad)
            sides = np.linalg.norm(q - np.roll(q, -1, axis=0), axis=1)
            if sides.min() < 4 or sides.max() / sides.min() > config.CARD_MAX_ASPECT:
                continue
            return q / self.s
        return None


class PortalTracker:
    """Stabilised portal geometry + opacity + playback gate."""

    def __init__(self, frame_w: int, frame_h: int):
        self.W, self.H = frame_w, frame_h
        self.corners: np.ndarray | None = None
        self.opacity = 0.0
        self.detected = False
        self.last_seen = -1e9
        self._pending = 0

    @property
    def playing(self) -> bool:
        """Video advances only while the card is (recently) detected."""
        return self.detected

    def update(self, raw: np.ndarray | None, dt: float, now: float):
        accepted = None
        snap = False
        if raw is not None:
            if self.corners is not None and self.opacity > 0.05:
                raw = match_cyclic(raw, self.corners)
                jump = np.linalg.norm(raw.mean(0) - self.corners.mean(0)) > config.CARD_JUMP_REJECT_FRAC * self.W
                a_old, a_new = quad_area(self.corners), quad_area(raw)
                ratio = a_new / max(a_old, 1.0)
                if jump or ratio < 0.4 or ratio > 2.5:
                    self._pending += 1
                    if self._pending >= config.CARD_CONFIRM_FRAMES:
                        accepted, snap = raw, True
                        self._pending = 0
                else:
                    self._pending = 0
                    accepted = raw
            else:
                accepted, snap = raw, True
                self._pending = 0

        if accepted is not None:
            if snap or self.corners is None:
                self.corners = accepted.astype(np.float32)
            else:
                motion = np.linalg.norm(accepted - self.corners, axis=1)  # per corner
                base_keep = config.CARD_CORNER_SMOOTHING ** (dt * 30.0) if dt > 0 else config.CARD_CORNER_SMOOTHING
                relax = np.clip(motion / config.CARD_CORNER_FAST_PX, 0, 1)
                # use the mean motion so the quad moves rigidly (no shear wobble)
                k = base_keep * (1.0 - float(relax.mean()) * 0.85)
                self.corners = self.corners * k + accepted * (1 - k)
            self.detected = True
            self.last_seen = now
        else:
            self.detected = False

        in_grace = (now - self.last_seen) < config.CARD_LOST_GRACE_SEC
        if self.detected or in_grace:
            self.opacity = min(1.0, self.opacity + dt / max(config.PORTAL_FADE_IN_SEC, 1e-3))
        else:
            self.opacity = max(0.0, self.opacity - dt / max(config.PORTAL_FADE_OUT_SEC, 1e-3))
