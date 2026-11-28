"""
config.py - every tunable setting of the app lives here.

Change values here instead of editing the other modules.
"""
from pathlib import Path

# ---------------------------------------------------------------- paths
BASE_DIR = Path(__file__).resolve().parent
VIDEO_DIR = BASE_DIR / "videos"          # input videos (never modified)
ZONES_DIR = BASE_DIR / "zones"           # one JSON per video: zones/<video_stem>.json
OUTPUT_DIR = BASE_DIR / "outputs"
DB_PATH = BASE_DIR / "occupancy.db"      # SQLite log of state changes

VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv"}
MAX_UPLOAD_MB = 500

# ---------------------------------------------------------------- detection (YOLO26)
MODEL_PATH = BASE_DIR / "yolo26m.pt"     # yolo26n missed seated people -> use the medium model
IMGSZ = 1280                             # large input size helps small / background people
CONF = 0.35                              # lower values create false detections
CLASSES = [0]                            # COCO class 0 = person (tables are manual zones)
DEVICE = 0                               # GPU 0 (RTX 3050); use "cpu" if no GPU
HALF = True                              # FP16 inference: faster, less VRAM
TRACKER = "bytetrack.yaml"               # built-in Ultralytics ByteTrack config

# ---------------------------------------------------------------- zone matching
# Zones are drawn on the TABLETOP. Guests sit around it, so each table gets a
# "seating area" = tabletop polygon grown outward by
#     buffer_ratio * (shorter side of the table)
# buffer_ratio is set per table in the zone editor ("buffer" in the zone JSON);
# tables without it use this default.
SEAT_BUFFER_RATIO = 0.5
# Match score = area(person box ∩ seating area) / area(person box).
# A person is assigned to the ONE table with the highest score, if score >= this.
MATCH_MIN_SCORE = 0.15

# ---------------------------------------------------------------- stationary check
# A person is "stationary" if their box centre moved less than
# STATIONARY_MAX_MOVE * box height during the last STATIONARY_WINDOW_S seconds.
# Only stationary people can turn a VACANT table OCCUPIED (filters people walking past).
STATIONARY_WINDOW_S = 2.0
STATIONARY_MAX_MOVE = 0.15

# ---------------------------------------------------------------- occupancy smoothing (seconds)
# Times are measured in VIDEO time (frame_index / fps) so the rules stay correct
# even when inference runs slower than real time.
# Per-video overrides are possible in the zone JSON: "enter_seconds", "exit_seconds", "match_min_score".
OCCUPY_AFTER_S = 2.0                     # VACANT -> OCCUPIED after a still person is present this long
VACATE_AFTER_S = 5.0                     # OCCUPIED -> VACANT after nobody is present this long

# ---------------------------------------------------------------- streaming / UI
LOOP_VIDEO = True                        # restart the video at the end (demo mode)
JPEG_QUALITY = 80                        # MJPEG stream quality (0-100)
STREAM_MAX_FPS = 25                      # cap for the MJPEG stream
STATUS_POLL_MS = 1000                    # dashboard polls /api/status this often

# Overlay colours are BGR (OpenCV). Status colours stay semantic: green / red.
COLOR_VACANT = (94, 197, 34)             # #22C55E
COLOR_OCCUPIED = (68, 68, 239)           # #EF4444
COLOR_PERSON = (28, 159, 255)            # #FF9F1C theme orange for person boxes
COLOR_SEATING = (0, 195, 255)            # #FFC300 amber: seating areas in debug mode
ZONE_FILL_ALPHA = 0.30                   # transparency of the zone fill

# Small videos (e.g. 352x288 CCTV) are upscaled for DISPLAY only, so labels stay readable.
# Detection always runs on the original frame.
DISPLAY_MIN_WIDTH = 960
LABEL_SCALE = 0.42                       # OpenCV font scale of the table labels (display pixels)

# Default overlay options (toggled live on the dashboard)
SHOW_LABELS = True
SHOW_BOXES = True
DEBUG_VIEW = False

# ---------------------------------------------------------------- server
HOST = "127.0.0.1"                       # local, single-user app
PORT = 5000
