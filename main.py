"""
DOOM — real-time AR magic-hands experience.

    python main.py                 # live webcam, fullscreen (ESC quits, R restarts captions)

Test-only options (never used for the live experience):
    --source FILE   feed a recorded video instead of the webcam
    --headless      no window; useful with --max-frames / --dump
    --max-frames N  stop after N frames
    --dump DIR      save every 15th output frame as JPG
"""
from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

import cv2
import numpy as np

import config

log = logging.getLogger("doom")


# ---------------------------------------------------------------------------
# Camera
# ---------------------------------------------------------------------------
class CameraStream:
    """Thin capture wrapper around cv2.VideoCapture (no background thread,
    avoiding GIL / DirectShow driver contention with MediaPipe XNNPACK)."""

    def __init__(self, source=None):
        self.cap = None
        self.is_file = source is not None
        if self.is_file:
            self.cap = cv2.VideoCapture(str(source))
            if not self.cap.isOpened():
                raise RuntimeError(f"cannot open test source {source}")
            self.file_fps = self.cap.get(cv2.CAP_PROP_FPS) or 30.0
            self._next_t = time.perf_counter()
        else:
            backends = {"DSHOW": cv2.CAP_DSHOW, "MSMF": cv2.CAP_MSMF, "ANY": cv2.CAP_ANY}
            fourcc = cv2.VideoWriter_fourcc(*config.CAMERA_FOURCC)
            for name in config.CAMERA_BACKENDS:
                api = backends.get(name, cv2.CAP_ANY)
                cap = cv2.VideoCapture(config.CAMERA_INDEX, api)
                if not cap.isOpened():
                    cap.release()
                    continue
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.FRAME_WIDTH)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.FRAME_HEIGHT)
                cap.set(cv2.CAP_PROP_FOURCC, fourcc)
                cap.set(cv2.CAP_PROP_FPS, config.TARGET_FPS)
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                ok, f = cap.read()
                if ok and f is not None:
                    self.cap = cap
                    log.info("camera %d opened via %s at %dx%d @ %.1f fps", config.CAMERA_INDEX, name,
                             f.shape[1], f.shape[0], cap.get(cv2.CAP_PROP_FPS))
                    break
                cap.release()
            if self.cap is None:
                raise RuntimeError(
                    f"could not open webcam index {config.CAMERA_INDEX} "
                    "(in use by another app, privacy setting blocked, or wrong CAMERA_INDEX)")
        self.failed = False
        self._fails = 0

    def read(self):
        if self.is_file:
            self._next_t += 1.0 / self.file_fps
            rem = self._next_t - time.perf_counter()
            if rem > 0:
                time.sleep(rem)
        ok, f = self.cap.read()
        if self.is_file and (not ok or f is None):
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, f = self.cap.read()
        if not ok or f is None:
            self._fails += 1
            if self._fails > 60:
                self.failed = True
            return None
        self._fails = 0
        return f

    def release(self):
        self.cap.release()


# ---------------------------------------------------------------------------
def setup_logging():
    config.LOG_DIR.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[logging.FileHandler(config.LOG_DIR / "doom_ar.log", encoding="utf-8"),
                  logging.StreamHandler(sys.stdout)])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Doctor Doom AR magic hands")
    ap.add_argument("--source", help="TEST ONLY: video file instead of webcam")
    ap.add_argument("--headless", action="store_true")
    ap.add_argument("--max-frames", type=int, default=0)
    ap.add_argument("--dump", help="save every 15th output frame here")
    ap.add_argument("--no-audio", action="store_true", help="disable audio playback")
    args = ap.parse_args(argv)
    setup_logging()

    # --- assets ------------------------------------------------------------
    import mandala_generator
    try:
        mandala_path, ring_path = mandala_generator.generate()
        logo_path = mandala_generator.generate_doom_logo()
    except Exception as e:
        log.error("mandala/logo generation failed: %s", e)
        return 1

    from audio_manager import AudioManager
    from hand_tracking import DoomLogoGesture, HandTracker, HandStateManager
    from portal_detector import CardDetector, PortalTracker
    from video_manager import DoomVideo
    from visual_effects import (
        Bloom, CaptionRenderer, DoomLogoRenderer, Grader, MandalaRenderer, PortalRenderer
    )

    W, H = config.FRAME_WIDTH, config.FRAME_HEIGHT
    try:
        tracker = HandTracker()
    except FileNotFoundError as e:
        log.error(str(e))
        return 1
    except Exception as e:
        log.exception("MediaPipe HandLandmarker failed to initialise: %s", e)
        return 1

    video = DoomVideo()
    log.info("portal video: %s%s", video.source, "  (PLACEHOLDER)" if video.is_placeholder else "")
    hands = HandStateManager(W)
    gesture = DoomLogoGesture(W, H)
    detector = CardDetector(W, H)
    portal = PortalTracker(W, H)
    grader = Grader(W, H)
    bloom = Bloom(W, H)
    mandalas = MandalaRenderer(mandala_path, ring_path)
    portal_fx = PortalRenderer()
    captions = CaptionRenderer(W, H)
    logo_fx = DoomLogoRenderer(logo_path, mandala_path, W, H)
    audio = AudioManager(enabled=config.AUDIO_ENABLED and not args.headless and not args.no_audio)

    try:
        cam = CameraStream(args.source)
    except Exception as e:
        log.error("camera error: %s", e)
        audio.close()
        tracker.close()
        return 1

    if not args.headless:
        cv2.namedWindow(config.WINDOW_NAME, cv2.WINDOW_NORMAL | cv2.WINDOW_GUI_NORMAL)
        if config.FULLSCREEN:
            cv2.setWindowProperty(config.WINDOW_NAME, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
        else:
            cv2.resizeWindow(config.WINDOW_NAME, W, H)

    dump_dir = Path(args.dump) if args.dump else None
    if dump_dir:
        dump_dir.mkdir(parents=True, exist_ok=True)

    frame = np.empty((H, W, 3), np.uint8)
    base = np.empty((H, W, 3), np.uint8)
    emission = np.zeros((H, W, 3), np.uint8)

    t_start = time.perf_counter()
    t_prev = t_start
    fps_t, fps_n = t_start, 0
    timings = np.zeros(4)
    n = 0
    code = 0
    log.info("running — ESC to quit")
    try:
        while True:
            raw = cam.read()
            if raw is None:
                if cam.failed:
                    log.error("camera stopped delivering frames")
                    code = 1
                    break
                continue
            now = time.perf_counter()
            dt = min(now - t_prev, 0.1)
            t_prev = now
            t = now - t_start

            # --- capture -> mirrored 720p working frame -----------------
            if raw.shape[1] != W or raw.shape[0] != H:
                raw = cv2.resize(raw, (W, H), interpolation=cv2.INTER_LINEAR)
            if config.MIRROR:
                cv2.flip(raw, 1, dst=frame)
            else:
                frame[:] = raw

            # --- perception -------------------------------------------------
            a0 = time.perf_counter()
            try:
                obs = tracker.process(frame)
            except Exception as e:
                log.warning("hand inference error: %s", e)
                obs = []
            a1 = time.perf_counter()
            hands.update(obs, dt, t)
            gesture.update(obs, dt, t)
            audio.set_charge(gesture.charge)
            if gesture.just_triggered:
                audio.trigger_impact()
            portal.update(detector.detect(frame), dt, t)
            video.update(dt, portal.playing)
            a2 = time.perf_counter()

            # --- render -----------------------------------------------------
            emission.fill(0)
            grader.apply(frame, base)
            portal_fx.render(base, emission, portal.corners, video.frame, portal.opacity, t)
            captions.render(base, t, dim=gesture.logo_alpha)
            mandalas.render(emission, list(hands.slots.values()), t, dt)
            logo_fx.render(base, emission, gesture, t, dt)
            cv2.add(base, emission, dst=base)
            bloom.apply(emission, base)
            a3 = time.perf_counter()

            if not args.headless:
                cv2.imshow(config.WINDOW_NAME, base)
                key = cv2.waitKey(1) & 0xFF
                if key == 27:
                    break
                if key in (ord("r"), ord("R")):
                    t_start = time.perf_counter()   # replay the caption timeline
                elif key in (ord("d"), ord("D")):
                    gesture.force_trigger()
                    audio.trigger_impact()
                elif key in (ord("m"), ord("M")):
                    audio.toggle_mute()
                try:
                    if cv2.getWindowProperty(config.WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
                        break
                except cv2.error:
                    break
            if dump_dir and n % 15 == 0:
                cv2.imwrite(str(dump_dir / f"frame_{n:05d}.jpg"), base, [cv2.IMWRITE_JPEG_QUALITY, 92])

            # --- internal FPS monitor (logs only, never on screen) --------
            n += 1
            fps_n += 1
            timings += (a1 - a0, a2 - a1, a3 - a2, time.perf_counter() - now)
            if now - fps_t >= config.LOG_FPS_EVERY_SEC:
                el = now - fps_t
                ms = timings / max(fps_n, 1) * 1000
                log.info("fps %.1f | hands %.1fms  card+video %.1fms  render %.1fms  total %.1fms | "
                         "hands=%d portal=%.2f", fps_n / el, ms[0], ms[1], ms[2], ms[3],
                         len(obs), portal.opacity)
                fps_t, fps_n, timings[:] = now, 0, 0
            if args.max_frames and n >= args.max_frames:
                break
    except KeyboardInterrupt:
        pass
    finally:
        audio.close()
        cam.release()
        tracker.close()
        video.release()
        cv2.destroyAllWindows()
        log.info("shutdown after %d frames", n)
    return code


if __name__ == "__main__":
    sys.exit(main())
