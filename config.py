"""
Central configuration for the Doctor Doom AR experience.

Every tunable knob lives here. Values are starting defaults; tweak them while
watching the live output. Colours are expressed in OpenCV's BGR order unless
noted otherwise.
"""
from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent
ASSETS = ROOT / "assets"
MODEL_PATH = ASSETS / "models" / "hand_landmarker.task"
DOOM_VIDEO_PATH = ASSETS / "doom" / "doom_loop.mp4"            # real footage (user supplied)
DOOM_PLACEHOLDER_PATH = ASSETS / "doom" / "doom_placeholder.mp4"  # labelled stand-in
FONT_PATH = ASSETS / "fonts" / "script_font.ttf"
MANDALA_PATH = ASSETS / "generated" / "sorcerer_mandala.png"
RING_PATH = ASSETS / "generated" / "sorcerer_ring.png"
DOOM_LOGO_PATH = ASSETS / "generated" / "doom_logo.png"
AUDIO_DIR = ASSETS / "audio"
LOG_DIR = ROOT / "logs"

# ---------------------------------------------------------------------------
# The two headline knobs
# ---------------------------------------------------------------------------
# HAND_SMOOTHING (0.0 - 0.95): fraction of the previous mandala state kept each
# frame (exponential moving average). Higher = silkier, more "floaty" motion
# with a bit more lag. Lower = snappier but more jitter. 0.6-0.85 is the sweet
# spot. The smoothing automatically relaxes during fast hand motion so the
# mandala never trails far behind the palm.
HAND_SMOOTHING = 0.75

# GLOW_STRENGTH (0.0 - 2.5): global multiplier for every bloom / glow layer
# (mandalas, portal border, captions). 0 = crisp lines only, 1 = cinematic,
# 2+ = blown-out neon. Lower it if the hands disappear behind the light.
GLOW_STRENGTH = 1.0

# ---------------------------------------------------------------------------
# Camera / display
# ---------------------------------------------------------------------------
CAMERA_INDEX = 0
FRAME_WIDTH = 1280
FRAME_HEIGHT = 720
TARGET_FPS = 30
MIRROR = True
FULLSCREEN = True
WINDOW_NAME = "DOOM"
# Try these OpenCV capture backends in order (Windows: DirectShow is usually
# fastest to open and supports MJPG 720p30; MSMF is the fallback).
CAMERA_BACKENDS = ("DSHOW", "MSMF", "ANY")
CAMERA_FOURCC = "MJPG"

# ---------------------------------------------------------------------------
# Hand tracking (MediaPipe Tasks HandLandmarker, VIDEO mode)
# ---------------------------------------------------------------------------
MAX_HANDS = 2
HAND_DETECTION_CONFIDENCE = 0.5
HAND_PRESENCE_CONFIDENCE = 0.5
HAND_TRACKING_CONFIDENCE = 0.5
# Inference image scale relative to the output frame (1.0 = full 720p frame).
INFERENCE_SCALE = 1.0
# Openness = max(fingertip -> palm-centre distance) / hand size (wrist -> middle
# MCP), measured on MediaPipe's metric world landmarks (rotation invariant).
# These map the raw ratio onto 0..1.
OPENNESS_CLOSED = 0.55   # ratio at (or below) a tight fist
OPENNESS_OPEN = 0.98     # ratio at (or above) a fully spread palm
HAND_SIZE_MIN_PX = 20.0  # minimum denominator for pixel hand size

# ---------------------------------------------------------------------------
# Mandala
# ---------------------------------------------------------------------------
MANDALA_TEXTURE_SIZE = 1024
# Diameter in output pixels for a hand of reference size (wrist->MCP = REF px).
MANDALA_BASE_SIZE = 70      # closed fist (collapsed ring) diameter
MANDALA_MAX_SIZE = 440      # fully open palm diameter
MANDALA_SCALE_WITH_HAND = True   # scale with apparent hand size (distance)
MANDALA_REF_HAND_PX = 120.0
MANDALA_SIZE_LIMITS = (40, 900)
MANDALA_SPIN_DEG_PER_SEC = 55.0  # spin speed when fully open
MANDALA_SPIN_MIN_FACTOR = 0.35   # spin speed factor when closed
MANDALA_FOLLOW_HAND_ROLL = 0.6   # how much palm roll adds to rotation (0..1)
MANDALA_FADE_IN_SEC = 0.25
MANDALA_FADE_OUT_SEC = 0.6
MANDALA_INTENSITY = 0.85         # brightness of the crisp mandala lines
MANDALA_INNER_FACTOR = 0.25      # relative brightness of counter-rotating inner copy
MANDALA_SNAP_DISTANCE = 0.25     # fraction of frame width: re-appear jump => snap
# Hand palm-light: soft green light spilled onto the hand beneath the mandala
PALM_LIGHT_STRENGTH = 0.20

# ---------------------------------------------------------------------------
# Glow / bloom / grade
# ---------------------------------------------------------------------------
GLOW_BLUR_RADIUS = 4          # tight bloom sigma, in 1/4-resolution pixels (~16 px full res)
GLOW_WIDE_BLUR_RADIUS = 12    # wide bloom sigma, in 1/4-resolution pixels (~48 px full res)
GLOW_TIGHT_GAIN = 1.15
GLOW_WIDE_GAIN = 0.85
GRADE_ENABLED = True
GRADE_DARKEN = 0.72           # global exposure of webcam image (1 = untouched)
GRADE_GREEN_TINT = 0.12       # 0 = neutral, push shadows/mids toward green
GRADE_CONTRAST = 1.12
VIGNETTE_STRENGTH = 0.55

# ---------------------------------------------------------------------------
# Colour palette (BGR)
# ---------------------------------------------------------------------------
PRIMARY_GREEN = (60, 255, 124)    # #7CFF3C
SECONDARY_GREEN = (20, 255, 57)   # #39FF14
DARK_GREEN = (10, 42, 11)         # #0B2A0A
PRIMARY_GREEN_RGB = (124, 255, 60)

# ---------------------------------------------------------------------------
# Green card portal
# ---------------------------------------------------------------------------
# HSV thresholds (OpenCV ranges: H 0-179, S 0-255, V 0-255).
CARD_HSV_LOWER = (35, 80, 60)
CARD_HSV_UPPER = (90, 255, 255)
CARD_DETECT_SCALE = 0.5          # run segmentation on a half-res frame
CARD_MIN_AREA = 9000             # minimum contour area in OUTPUT pixels
CARD_MAX_AREA_FRAC = 0.85        # reject blobs covering most of the frame
CARD_APPROX_EPSILON = 0.03       # approxPolyDP epsilon as fraction of perimeter
CARD_EPSILON_SEARCH = (0.02, 0.025, 0.03, 0.04, 0.05, 0.06)
CARD_MIN_SOLIDITY = 0.85         # contour area / convex hull area
CARD_MAX_ASPECT = 4.0            # longest / shortest side
CARD_MORPH_KERNEL = 5
CARD_CORNER_SMOOTHING = 0.6      # EMA weight of previous corners (slow motion)
CARD_CORNER_FAST_PX = 40.0       # corner motion where smoothing fully relaxes
CARD_JUMP_REJECT_FRAC = 0.35     # centroid jump (fraction of width) needing confirmation
CARD_CONFIRM_FRAMES = 2
CARD_LOST_GRACE_SEC = 0.15       # keep portal at full opacity briefly on dropout
PORTAL_FADE_IN_SEC = 0.35
PORTAL_FADE_OUT_SEC = 0.6
PORTAL_EXPAND = 1.03             # enlarge quad slightly to hide card's green edge
PORTAL_EDGE_THICKNESS = 2
PORTAL_GLOW_DILATE = 9
PORTAL_GLOW_BLUR = 21
PORTAL_INNER_VIGNETTE = 0.45     # darken video edges inside portal
PORTAL_GREEN_GRADE = 0.18        # tint the Doom video toward green

# ---------------------------------------------------------------------------
# Doom video
# ---------------------------------------------------------------------------
DOOM_ASPECT = 16 / 9
DOOM_WORK_WIDTH = 960            # decoded frames are cropped/resized to this

# ---------------------------------------------------------------------------
# Captions
# ---------------------------------------------------------------------------
# (start_sec, end_sec or None for "until the end", text, font_px, style, tracking_px)
CAPTIONS = (
    (0.0, 3.0, "hell answers to me", 76, "script", 0),
    (3.0, 6.0, "for i am", 96, "script", 0),
    (6.0, None, "DOOM", 142, "title", 20),
)
CAPTION_Y_FRAC = 0.60
CAPTION_FADE_IN_SEC = 0.6
CAPTION_FADE_OUT_SEC = 0.5
CAPTION_WRITE_ON_SEC = 1.1       # handwriting left-to-right reveal duration
CAPTION_GLOW_RADIUS = 10
CAPTION_STROKE_PX = 3
CAPTION_SHADOW_ALPHA = 0.88
CAPTION_SHADOW_BLUR = 10
CAPTION_COLOR_RGB = (245, 255, 238)   # crisp bright pale-green core
CAPTION_GLOW_RGB = (124, 255, 60)

# ---------------------------------------------------------------------------
# Pyramid -> Spread DOOM Logo Gesture
# ---------------------------------------------------------------------------
PYRAMID_INDEX_DIST = 0.95        # max index-tip distance / avg hand size
PYRAMID_THUMB_DIST = 1.15        # max thumb-tip distance / avg hand size
PYRAMID_PALM_MAX_DIST = 3.2      # max palm separation / avg hand size
PYRAMID_CHARGE_SEC = 0.35        # time holding pyramid to fully charge
PYRAMID_RELEASE_WINDOW = 1.4     # time window after pyramid to spread hands
PYRAMID_SPREAD_DIST = 2.15       # min palm separation / avg hand size to unleash
PYRAMID_SPREAD_OPENNESS = 0.45   # min mean hand openness to trigger logo
LOGO_MIN_HOLD_SEC = 3.5          # minimum time DOOM logo stays visible
LOGO_MAX_HOLD_SEC = 9.0          # max time before fading out
LOGO_FADE_OUT_SEC = 0.8
LOGO_SIZE_FRAC = 0.62            # logo diameter relative to frame height

# ---------------------------------------------------------------------------
# Audio
# ---------------------------------------------------------------------------
AUDIO_ENABLED = True
AUDIO_BGM_VOLUME = 0.45
AUDIO_SFX_VOLUME = 0.85

# ---------------------------------------------------------------------------
# Debug
# ---------------------------------------------------------------------------
LOG_FPS_EVERY_SEC = 5.0          # FPS goes to logs/, never on screen
