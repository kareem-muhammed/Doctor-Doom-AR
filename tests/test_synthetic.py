"""
Synthetic / offline tests (no webcam needed). These are SIMULATED inputs:
they verify geometry, detection, rendering and playback logic, not live
webcam behaviour.

    python tests/test_synthetic.py
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import config  # noqa: E402
from hand_tracking import lerp_angle, HandStateManager, HandObservation  # noqa: E402
from portal_detector import CardDetector, PortalTracker, order_corners, match_cyclic  # noqa: E402

OUT = ROOT / "logs" / "test_output"
OUT.mkdir(parents=True, exist_ok=True)
W, H = config.FRAME_WIDTH, config.FRAME_HEIGHT
results = []


def check(name, cond, info=""):
    results.append((name, bool(cond)))
    print(f"[{'PASS' if cond else 'FAIL'}] {name} {info}")


def scene_with_card(quad, bg_noise=True, extra_green=False):
    rng = np.random.default_rng(0)
    img = np.full((H, W, 3), (70, 60, 55), np.uint8)
    if bg_noise:
        img = cv2.add(img, rng.integers(0, 40, (H, W, 3), dtype=np.uint8))
    cv2.fillConvexPoly(img, quad.astype(np.int32), (40, 230, 60))   # neon green card (BGR)
    if extra_green:  # a small green distractor (e.g. a plant / sticker)
        cv2.circle(img, (120, 120), 35, (40, 210, 50), -1)
    return img


def test_corner_ordering():
    q = np.array([[300, 200], [700, 180], [720, 500], [280, 520]], np.float32)
    for k in range(4):
        shuffled = np.roll(q, k, axis=0)[::(-1 if k % 2 else 1)]
        check(f"order_corners permutation {k}", np.allclose(order_corners(shuffled), q))
    # rotated 30 degrees
    c = np.array([640, 360], np.float32)
    ang = np.radians(30)
    R = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]], np.float32)
    rq = (q - c) @ R.T + c
    o = order_corners(rq[[2, 0, 3, 1]])
    v1, v2 = o[1] - o[0], o[2] - o[1]
    cross = float(v1[0] * v2[1] - v1[1] * v2[0])
    check("order_corners clockwise for rotated card", cross > 0)
    # cyclic matching keeps identity past 45 degrees
    prev = order_corners(q)
    shifted = np.roll(prev, 1, axis=0) + 3
    check("match_cyclic prevents swap", np.allclose(match_cyclic(shifted, prev), prev + 3))


def test_card_detection():
    det = CardDetector(W, H)
    quads = {
        "frontal": np.array([[420, 200], [860, 200], [860, 480], [420, 480]], np.float32),
        "perspective": np.array([[400, 230], [880, 180], [840, 520], [450, 470]], np.float32),
        "rotated": np.array([[640, 140], [880, 360], [640, 580], [400, 360]], np.float32),
    }
    for name, q in quads.items():
        img = scene_with_card(q, extra_green=True)
        t0 = time.perf_counter()
        got = det.detect(img)
        ms = (time.perf_counter() - t0) * 1000
        if got is None:
            check(f"card detect {name}", False, "no detection")
            continue
        err = np.abs(match_cyclic(got, order_corners(q)) - order_corners(q)).max()
        check(f"card detect {name}", err < 8, f"max corner err {err:.1f}px, {ms:.1f}ms")
    # a card partly occluded by a "finger" bar on one edge
    q = quads["frontal"]
    img = scene_with_card(q)
    cv2.rectangle(img, (600, 455), (650, 520), (120, 140, 190), -1)
    got = det.detect(img)
    ok = got is not None and np.abs(match_cyclic(got, q) - q).max() < 12
    check("card detect with finger occluding edge", ok)
    # no card -> nothing
    check("no false positive on plain scene", det.detect(scene_with_card(np.zeros((4, 2)) - 10)) is None)
    # small green blob only -> rejected
    img = np.full((H, W, 3), 60, np.uint8)
    cv2.circle(img, (640, 360), 40, (40, 230, 60), -1)
    check("reject small green blob", det.detect(img) is None)
    # large green circle (not a quad) -> rejected
    img = np.full((H, W, 3), 60, np.uint8)
    cv2.circle(img, (640, 360), 200, (40, 230, 60), -1)
    check("reject non-quadrilateral green blob", det.detect(img) is None)


def test_portal_tracker():
    pt = PortalTracker(W, H)
    q = np.array([[420, 200], [860, 200], [860, 480], [420, 480]], np.float32)
    dt = 1 / 30
    t = 0.0
    rng = np.random.default_rng(1)
    for _ in range(30):
        t += dt
        pt.update(q + rng.normal(0, 1.5, q.shape).astype(np.float32), dt, t)
    check("portal fades in", pt.opacity == 1.0)
    jitter_in = 1.5
    resid = []
    for _ in range(60):
        t += dt
        pt.update(q + rng.normal(0, jitter_in, q.shape).astype(np.float32), dt, t)
        resid.append(np.abs(pt.corners - q).mean())
    check("corner EMA reduces jitter", np.mean(resid) < jitter_in * 0.8, f"residual {np.mean(resid):.2f}px")
    # one-frame bogus jump is rejected
    before = pt.corners.copy()
    t += dt
    pt.update(q + 500, dt, t)
    check("single-frame jump rejected", np.allclose(pt.corners, before))
    # dropout: geometry kept, opacity fades, playback stops
    for _ in range(5):
        t += dt
        pt.update(None, dt, t)
    check("playback frozen when card lost", not pt.playing)
    check("geometry preserved on dropout", np.allclose(pt.corners, before))
    for _ in range(30):
        t += dt
        pt.update(None, dt, t)
    check("portal fully faded after loss", pt.opacity == 0.0)


def test_perspective_warp():
    from visual_effects import PortalRenderer
    base = np.zeros((H, W, 3), np.uint8)
    em = np.zeros_like(base)
    vid = np.zeros((540, 960, 3), np.uint8)
    vid[:270, :480] = (0, 0, 255)      # red top-left quadrant
    vid[270:, 480:] = (255, 0, 0)      # blue bottom-right quadrant
    q = np.array([[400, 230], [880, 180], [840, 520], [450, 470]], np.float32)
    old = config.PORTAL_EXPAND
    config.PORTAL_EXPAND = 1.0
    PortalRenderer().render(base, em, q, vid, 1.0, 0.0)
    config.PORTAL_EXPAND = old
    near_tl = base[int(q[0][1]) + 15, int(q[0][0]) + 25]
    near_br = base[int(q[2][1]) - 15, int(q[2][0]) - 25]
    outside = base[50, 50]
    check("warp maps video TL to card TL", near_tl[2] > 200 and near_tl[0] < 50, str(near_tl))
    check("warp maps video BR to card BR", near_br[0] > 200 and near_br[2] < 50, str(near_br))
    check("pixels outside portal untouched", outside.sum() == 0)
    check("portal edge glow emitted", em.max() > 100)


def test_angle_and_hand_state():
    check("lerp_angle wraps 350->10", abs(lerp_angle(350, 10, 0.5) % 360 - 0) < 1e-6)
    check("lerp_angle wraps 10->350", abs(lerp_angle(10, 350, 0.5) % 360 - 0) < 1e-6)
    mgr = HandStateManager(W)

    def obs(label, x, y, op):
        pts = np.zeros((21, 2), np.float32)
        pts[9] = (x, y)
        pts[0] = (x, y + 120)
        return HandObservation(label, 0.9, pts, np.array([x, y], np.float32), 120.0, op, 1.0, 0.0)

    t, dt = 0.0, 1 / 30
    for _ in range(20):
        t += dt
        mgr.update([obs("Left", 300, 360, 1.0), obs("Right", 980, 360, 0.0)], dt, t)
    L, R = mgr.slots["Left"], mgr.slots["Right"]
    check("both mandalas visible", L.alpha == 1.0 and R.alpha == 1.0)
    check("open hand larger than fist", L.size > R.size * 2.5, f"{L.size:.0f} vs {R.size:.0f}")
    r0L, r0R = L.spin, R.spin
    for _ in range(10):
        t += dt
        mgr.update([obs("Left", 300, 360, 1.0), obs("Right", 980, 360, 1.0)], dt, t)
    check("opposite spin directions", (L.spin - r0L) > 0 > (R.spin - r0R))
    # handedness flip on a single hand keeps identity
    for _ in range(3):
        t += dt
        mgr.update([obs("Right", 305, 360, 1.0)], dt, t)
    check("handedness flicker keeps slot", mgr.slots["Left"].detected and not mgr.slots["Right"].detected)
    # smoothing: a step change does not jump instantly
    p_before = L.pos.copy()
    t += dt
    mgr.update([obs("Left", 340, 360, 1.0)], dt, t)
    moved = L.pos[0] - p_before[0]
    check("position EMA smooths steps", 0 < moved < 40, f"moved {moved:.1f}/35px")
    # disappearance fades out gradually
    t += dt
    mgr.update([], dt, t)
    check("mandala fades instead of vanishing", 0 < L.alpha < 1)


def test_video_manager():
    from video_manager import DoomVideo
    v = DoomVideo()
    check("doom video opened", v.frame is not None, f"source={v.source} placeholder={v.is_placeholder}")
    f0 = v.frame.copy()
    for _ in range(30):
        v.update(1 / 30, playing=False)
    check("video frozen while portal hidden", np.array_equal(v.frame, f0))
    for _ in range(5):
        v.update(1 / 30, playing=True)
    check("video advances while portal visible", not np.array_equal(v.frame, f0))
    n = int(v.count) + 40
    ok = True
    for _ in range(n):
        v.update(1 / v.fps, playing=True)
        ok &= v.frame is not None and v.frame.shape == (v.H, v.W, 3)
    check("video loops past end without error", ok, f"{n} frames, count={v.count}")
    v.release()


def test_doom_logo_gesture():
    from hand_tracking import DoomLogoGesture
    g = DoomLogoGesture(W, H)

    def make_hand(label, palm_x, palm_y, idx_tip, thm_tip, thm_mcp, op=0.8):
        pts = np.zeros((21, 2), np.float32)
        pts[0] = (palm_x, palm_y + 120)
        pts[9] = (palm_x, palm_y)
        pts[8] = idx_tip
        pts[4] = thm_tip
        pts[2] = thm_mcp
        return HandObservation(label, 0.95, pts, np.array([palm_x, palm_y], np.float32), 120.0, op, 0.9, 0.0)

    dt, t = 1 / 30, 0.0
    # Wide spread hands alone do not trigger
    for _ in range(10):
        t += dt
        L = make_hand("Left", 300, 420, (280, 260), (380, 390), (350, 420), 0.9)
        R = make_hand("Right", 980, 420, (1000, 260), (900, 390), (930, 420), 0.9)
        g.update([L, R], dt, t)
    check("spread without pyramid stays idle", g.state == g.IDLE and g.logo_alpha == 0.0)

    # Hold pyramid for 0.45s -> charges to 1.0
    for _ in range(14):
        t += dt
        L = make_hand("Left", 560, 400, (630, 240), (615, 360), (540, 390), 0.3)
        R = make_hand("Right", 720, 400, (650, 240), (665, 360), (740, 390), 0.3)
        g.update([L, R], dt, t)
    check("pyramid charges energy", g.state == g.CHARGING and g.charge > 0.9 and g.triangle_pts is not None)

    # Begin opening -> ARMED (fingers part, palms still < spread threshold), then spread wide -> REVEALED
    t += dt
    L_arm = make_hand("Left", 535, 400, (530, 240), (545, 360), (515, 390), 0.5)
    R_arm = make_hand("Right", 745, 400, (750, 240), (735, 360), (765, 390), 0.5)
    g.update([L_arm, R_arm], dt, t)
    check("releasing pyramid arms trigger", g.state == g.ARMED)

    t += dt
    L_spr = make_hand("Left", 300, 420, (280, 250), (390, 390), (350, 420), 0.9)
    R_spr = make_hand("Right", 980, 420, (1000, 250), (890, 390), (930, 420), 0.9)
    g.update([L_spr, R_spr], dt, t)
    check("spreading hands reveals DOOM logo", g.state == g.REVEALED and g.just_triggered and g.logo_alpha == 1.0)

    # Hold past min hold, then drop hands -> fades smoothly back to IDLE
    for _ in range(int(config.LOGO_MIN_HOLD_SEC * 30) + 5):
        t += dt
        g.update([L_spr, R_spr], dt, t)
    for _ in range(35):
        t += dt
        g.update([], dt, t)
    check("DOOM logo fades cleanly after hold", g.state == g.IDLE and g.logo_alpha == 0.0)


def test_audio_manager():
    from audio_manager import AudioManager
    am = AudioManager(enabled=False)
    check("audio synth assets created",
          (config.AUDIO_DIR / "doom_ambient.wav").exists()
          and (config.AUDIO_DIR / "doom_charge.wav").exists()
          and (config.AUDIO_DIR / "doom_impact.wav").exists())
    check("audio buffers stereo float32", am.bgm.ndim == 2 and am.bgm.shape[1] == 2 and am.imp.shape[1] == 2)
    am.set_charge(0.8)
    am.trigger_impact()
    m1 = am.toggle_mute()
    m2 = am.toggle_mute()
    am.close()
    check("audio mute toggle & controls work", m1 is True and m2 is False)


def test_full_render():
    import mandala_generator
    from hand_tracking import DoomLogoGesture, MandalaState
    from visual_effects import Bloom, CaptionRenderer, DoomLogoRenderer, Grader, MandalaRenderer, PortalRenderer
    from video_manager import DoomVideo
    mp, rp = mandala_generator.generate()
    lp = mandala_generator.generate_doom_logo()
    tex = cv2.imread(str(mp), cv2.IMREAD_UNCHANGED)
    ltex = cv2.imread(str(lp), cv2.IMREAD_UNCHANGED)
    check("mandala texture RGBA 1024", tex is not None and tex.shape == (1024, 1024, 4))
    check("mandala background transparent", tex[0, 0, 3] == 0 and tex[..., 3].max() == 255)
    check("doom logo texture RGBA 1024", ltex is not None and ltex.shape == (1024, 1024, 4) and ltex[0, 0, 3] == 0)

    q = np.array([[470, 170], [820, 150], [800, 380], [480, 360]], np.float32)
    frame = scene_with_card(q)
    grader, bloom = Grader(W, H), Bloom(W, H)
    mr, pr, cr, lr = MandalaRenderer(mp, rp), PortalRenderer(), CaptionRenderer(W, H), DoomLogoRenderer(lp, mp, W, H)
    v = DoomVideo()
    for _ in range(10):
        v.update(1 / 30, True)
    L = MandalaState("Left", 1, pos=np.array([300, 380], np.float32), size=420, openness=1, rot=20, alpha=1)
    R = MandalaState("Right", -1, pos=np.array([1000, 400], np.float32), size=90, openness=0.05, rot=80, alpha=1)
    base = np.empty_like(frame)
    em = np.zeros_like(frame)
    det, pt, gest = CardDetector(W, H), PortalTracker(W, H), DoomLogoGesture(W, H)
    times = []
    for tt in [1.5, 4.5, 8.0]:
        for k in range(12):   # warm up portal opacity & sparks
            pt.update(det.detect(frame), 1 / 30, tt + k / 30)
            t0 = time.perf_counter()
            em.fill(0)
            grader.apply(frame, base)
            pr.render(base, em, pt.corners, v.frame, pt.opacity, tt)
            cr.render(base, tt, dim=gest.logo_alpha)
            mr.render(em, [L, R], tt, 1 / 30)
            lr.render(base, em, gest, tt, 1 / 30)
            cv2.add(base, em, dst=base)
            bloom.apply(em, base)
            times.append(time.perf_counter() - t0)
        cv2.imwrite(str(OUT / f"render_t{tt:.1f}.jpg"), base)
    ms = np.median(times) * 1000
    check("full render pipeline under 25ms (median)", ms < 25, f"{ms:.1f}ms")

    # Visual inspection shots on bright real-room photo (hands_open.jpg)
    room = cv2.resize(cv2.imread(str(ROOT / "tests" / "data" / "hands_open.jpg")), (W, H))
    # 1) Bright-background caption visibility check ("hell answers to me")
    em.fill(0); grader.apply(room, base); cr.render(base, 1.5); bloom.apply(em, base)
    cv2.imwrite(str(OUT / "render_captions_bright.jpg"), base)
    # 2) Pyramid charging preview
    gest.state = gest.CHARGING
    gest.charge = 0.95
    gest.triangle_pts = np.array([[640, 210], [510, 430], [770, 430]], np.float32)
    em.fill(0); grader.apply(room, base); lr.render(base, em, gest, 2.0, 1 / 30)
    cv2.add(base, em, dst=base); bloom.apply(em, base)
    cv2.imwrite(str(OUT / "render_pyramid.jpg"), base)
    # 3) DOOM logo unleashed with open hands + arcs + shockwave
    gest.force_trigger()
    gest.reveal_t = 0.38
    gest.logo_scale = 1.0
    gest.shockwave = 0.45
    gest.palm_points = [np.array([250, 415], np.float32), np.array([1035, 418], np.float32)]
    L2 = MandalaState("Left", 1, pos=np.array([250, 415], np.float32), size=390, openness=0.9, rot=15, alpha=1)
    R2 = MandalaState("Right", -1, pos=np.array([1035, 418], np.float32), size=390, openness=0.9, rot=45, alpha=1)
    em.fill(0); grader.apply(room, base); mr.render(em, [L2, R2], 3.0, 1 / 30)
    lr.render(base, em, gest, 3.0, 1 / 30)
    cv2.add(base, em, dst=base); bloom.apply(em, base)
    cv2.imwrite(str(OUT / "render_logo_unleashed.jpg"), base)
    v.release()


if __name__ == "__main__":
    test_corner_ordering()
    test_card_detection()
    test_portal_tracker()
    test_perspective_warp()
    test_angle_and_hand_state()
    test_doom_logo_gesture()
    test_audio_manager()
    test_video_manager()
    test_full_render()
    failed = [n for n, ok in results if not ok]
    print(f"\n{len(results) - len(failed)}/{len(results)} passed")
    sys.exit(1 if failed else 0)
