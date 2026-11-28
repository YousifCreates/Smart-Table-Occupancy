"""
app.py - Flask web app for Smart Restaurant Table Occupancy Detection.

Run:  python app.py   ->  http://127.0.0.1:5000

One background thread (VideoWorker) reads the selected video, runs
YOLO26 + ByteTrack, matches people to table zones, smooths the table
states and draws the annotated frame. Flask routes only read the latest
frame / status (protected by a lock), so the web UI never blocks detection.
"""
import threading
import time
from pathlib import Path

import cv2
import numpy as np
from flask import Flask, Response, abort, jsonify, redirect, render_template, request, url_for
from werkzeug.utils import secure_filename

import config
import database
from detector import PersonDetector
from occupancy import (OCCUPIED, OVERRIDE_KEYS, OccupancyManager, load_zones, polygon_rings, save_zones,
                       seating_area, zones_path)

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = config.MAX_UPLOAD_MB * 1024 * 1024

SNAPSHOT_EVERY_S = 5.0   # how often overall occupancy % is written to the DB
MAX_BUFFER = 1.5         # seating buffer slider range: 0 - 150 % of the table's shorter side

# Overlay options, toggled live from the dashboard (single-user app -> one global dict).
VIEW = {"labels": config.SHOW_LABELS, "boxes": config.SHOW_BOXES, "debug": config.DEBUG_VIEW}


# ================================================================ video helpers
def list_videos():
    """File names (with spaces, unchanged) of all videos in videos/."""
    config.VIDEO_DIR.mkdir(exist_ok=True)
    return sorted(p.name for p in config.VIDEO_DIR.iterdir()
                  if p.is_file() and p.suffix.lower() in config.VIDEO_EXTENSIONS)


def resolve_video(name):
    """
    Map a name from a URL / request to a real file in videos/.
    Only names that appear in the folder listing are accepted, which blocks
    path tricks like '../app.py' while keeping spaces in existing names.
    """
    if name not in list_videos():
        abort(404, f"Unknown video: {name}")
    return config.VIDEO_DIR / name


def read_first_frame(path):
    cap = cv2.VideoCapture(str(path))
    ok, frame = cap.read()
    cap.release()
    return frame if ok else None


def fmt_time(seconds):
    """93 -> '01:33', 3720 -> '1:02:00'."""
    s = int(seconds)
    h, m, s = s // 3600, (s % 3600) // 60, s % 60
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


# ================================================================ drawing
FONT = cv2.FONT_HERSHEY_SIMPLEX
DOT_GAP = 12                 # space for the "·" separator between label parts
PAD = 4


def label_size(parts, scale):
    """Width / height in pixels of a label made of text parts."""
    sizes = [cv2.getTextSize(p, FONT, scale, 1)[0] for p in parts]
    w = sum(sz[0] for sz in sizes) + DOT_GAP * (len(parts) - 1) + 2 * PAD
    h = max(sz[1] for sz in sizes) + 2 * PAD + 3
    return w, h


def draw_label(img, parts, x, y, scale=0.42, dot_color=(255, 255, 255)):
    """
    Draw text parts separated by small dots ("T1 · Occupied · 03:12") on a
    black semi-transparent box with white text. (x, y) is the top-left corner.
    OpenCV fonts have no '·' glyph, so the dots are drawn as circles.
    Returns the rectangle (x, y, w, h) that was used.
    """
    w, h = label_size(parts, scale)
    H, W = img.shape[:2]
    x = int(max(0, min(x, W - w)))                  # keep the label inside the frame
    y = int(max(0, min(y, H - h)))
    w, h = min(w, W - x), min(h, H - y)

    roi = img[y:y + h, x:x + w]
    roi[:] = (roi * 0.35).astype(np.uint8)          # darken = black at ~65 % opacity

    cx, base = x + PAD, y + h - PAD - 2
    for i, text in enumerate(parts):
        cv2.putText(img, text, (cx, base), FONT, scale, (255, 255, 255), 1, cv2.LINE_AA)
        cx += cv2.getTextSize(text, FONT, scale, 1)[0][0]
        if i < len(parts) - 1:
            cv2.circle(img, (cx + DOT_GAP // 2, y + h // 2), 2, dot_color, -1, cv2.LINE_AA)
            cx += DOT_GAP
    return x, y, w, h


def overlaps(a, b, margin=2):
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    return ax < bx + bw + margin and bx < ax + aw + margin and ay < by + bh + margin and by < ay + ah + margin


def place_label(center, size, placed, frame_wh):
    """
    Simple collision avoidance: try the zone centroid first, then shift the
    label down / up / sideways until it no longer overlaps an already placed label.
    """
    (cx, cy), (w, h), (W, H) = center, size, frame_wh
    dy, dx = h + 3, w // 2 + 6
    for ox, oy in [(0, 0), (0, dy), (0, -dy), (dx, 0), (-dx, 0), (0, 2 * dy), (0, -2 * dy),
                   (dx, dy), (-dx, dy), (dx, -dy), (-dx, -dy), (0, 3 * dy), (0, -3 * dy)]:
        x = int(max(0, min(cx - w / 2 + ox, W - w)))
        y = int(max(0, min(cy - h / 2 + oy, H - h)))
        rect = (x, y, w, h)
        if not any(overlaps(rect, r) for r in placed):
            return rect
    return int(max(0, cx - w / 2)), int(max(0, cy - h / 2)), w, h     # crowded: keep the centroid


def dashed_polyline(img, pts, color, dash=8, gap=6, thickness=1):
    """OpenCV has no dashed lines, so draw short segments along each edge."""
    pts = list(pts) + [pts[0]]
    for (x1, y1), (x2, y2) in zip(pts[:-1], pts[1:]):
        length = float(np.hypot(x2 - x1, y2 - y1))
        if length < 1:
            continue
        for d in np.arange(0, length, dash + gap):
            a, b = d / length, min(d + dash, length) / length
            p = (int(x1 + (x2 - x1) * a), int(y1 + (y2 - y1) * a))
            q = (int(x1 + (x2 - x1) * b), int(y1 + (y2 - y1) * b))
            cv2.line(img, p, q, color, thickness, cv2.LINE_AA)


def draw_frame(frame, manager, detections, matches, fps, view):
    """
    Zones (green/red), person boxes with IDs, table labels and the FPS counter.
    view = {"labels", "boxes", "debug"} toggles from the dashboard.
    Small videos are upscaled for display only, so the text stays readable.
    Returns the annotated (possibly resized) frame.
    """
    H, W = frame.shape[:2]
    s = max(1.0, config.DISPLAY_MIN_WIDTH / W)
    if s > 1:
        frame = cv2.resize(frame, (round(W * s), round(H * s)), interpolation=cv2.INTER_LINEAR)
    H, W = frame.shape[:2]

    def scaled(pts):
        return (np.asarray(pts, dtype=np.float32) * s).astype(np.int32)

    # 1) tabletop zones: semi-transparent fill + outline
    overlay = frame.copy()
    for table in manager.tables:
        color = config.COLOR_OCCUPIED if table.state == OCCUPIED else config.COLOR_VACANT
        cv2.fillPoly(overlay, [scaled(table.points)], color)
    cv2.addWeighted(overlay, config.ZONE_FILL_ALPHA, frame, 1 - config.ZONE_FILL_ALPHA, 0, frame)
    for table in manager.tables:
        color = config.COLOR_OCCUPIED if table.state == OCCUPIED else config.COLOR_VACANT
        cv2.polylines(frame, [scaled(table.points)], True, color, 2, cv2.LINE_AA)

    # 2) debug: seating areas (buffered zones) as dashed amber outlines
    if view["debug"]:
        for table in manager.tables:
            for ring in table.seat_rings:
                dashed_polyline(frame, scaled(ring).tolist(), config.COLOR_SEATING, thickness=1)

    placed = [(0, 0, 110, 30)]                      # keep the FPS corner free

    # 3) person boxes (always shown in debug mode)
    if view["boxes"] or view["debug"]:
        for det in detections:
            x1, y1, x2, y2 = scaled(det["box"]).tolist()
            m = matches.get(det["track_id"], {})
            if view["debug"]:
                matched = m.get("table") is not None
                color = config.COLOR_PERSON if matched else (140, 140, 140)
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2 if matched else 1, cv2.LINE_AA)
                # stationary marker: filled circle = still, hollow circle = moving
                c = ((x1 + x2) // 2, y1 + 9)
                cv2.circle(frame, c, 6, (0, 0, 0), -1, cv2.LINE_AA)
                cv2.circle(frame, c, 5, (255, 255, 255), -1 if m.get("stationary") else 1, cv2.LINE_AA)
                parts = [f"#{det['track_id']}", m.get("table") or "-", f"{m.get('score', 0):.2f}"]
                draw_label(frame, parts, x1, y1 - 20, scale=0.38)
            else:
                cv2.rectangle(frame, (x1, y1), (x2, y2), config.COLOR_PERSON, 2, cv2.LINE_AA)
                draw_label(frame, [f"#{det['track_id']}"], x1, y1 - 20, scale=0.38)

    # 4) table labels at the zone centroid, shifted if they would overlap
    if view["labels"]:
        for table in manager.tables:
            occupied = table.state == OCCUPIED
            color = config.COLOR_OCCUPIED if occupied else config.COLOR_VACANT
            parts = [table.id, "Occupied" if occupied else "Vacant"]
            if occupied:
                parts.append(fmt_time(table.dwell(manager.time)))
            c = table.poly.centroid
            rect = place_label((c.x * s, c.y * s), label_size(parts, config.LABEL_SCALE), placed, (W, H))
            draw_label(frame, parts, rect[0], rect[1], scale=config.LABEL_SCALE, dot_color=color)
            placed.append(rect)

    draw_label(frame, [f"FPS {fps:.1f}"], 8, 8, scale=0.45)
    return frame


def placeholder_jpeg(text):
    img = np.full((360, 640, 3), 10, np.uint8)
    size = cv2.getTextSize(text, FONT, 0.7, 2)[0]
    cv2.putText(img, text, ((640 - size[0]) // 2, 180), FONT, 0.7, (28, 159, 255), 2, cv2.LINE_AA)
    return cv2.imencode(".jpg", img)[1].tobytes()


# ================================================================ background worker
class VideoWorker(threading.Thread):
    """Processes one video in a loop until stop() is called."""

    def __init__(self, video_name, detector):
        super().__init__(daemon=True)
        self.video_name = video_name
        self.path = config.VIDEO_DIR / video_name
        self.detector = detector
        self.stop_event = threading.Event()
        self.lock = threading.Lock()
        self.jpeg = placeholder_jpeg("Loading video ...")
        self.frame_id = 0
        self.status = {"video": video_name, "running": True, "has_zones": False, "tables": [],
                       "occupied": 0, "total": 0, "occupancy_pct": 0.0, "fps": 0.0}

    def stop(self):
        self.stop_event.set()
        self.join(timeout=10)

    def get_frame(self):
        with self.lock:
            return self.frame_id, self.jpeg

    def get_status(self):
        with self.lock:
            return dict(self.status)

    def _log_events(self, events):
        for e in events:
            database.log_event(self.video_name, e)

    def run(self):
        try:
            self._loop()
        except Exception as exc:                       # show the error on the dashboard
            with self.lock:
                self.status.update(running=False, error=str(exc))
                self.jpeg = placeholder_jpeg("Error - see dashboard")
            raise

    def _loop(self):
        cap = cv2.VideoCapture(str(self.path))
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open {self.video_name}")
        video_fps = cap.get(cv2.CAP_PROP_FPS) or 25
        n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        size = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))

        zones = load_zones(self.video_name, size)
        has_zones = bool(zones["tables"])
        manager = OccupancyManager(zones)
        self.detector.reset()

        frame_idx, fps = 0, 0.0
        last_tick = time.perf_counter()
        wall_start = last_tick
        next_snapshot = 0.0

        while not self.stop_event.is_set():
            ok, frame = cap.read()
            if not ok:                                  # end of video
                self._log_events(manager.close())
                if not config.LOOP_VIDEO:
                    break
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                manager = OccupancyManager(zones)        # fresh states for the new loop
                self.detector.reset()                    # fresh track IDs
                frame_idx, wall_start = 0, time.perf_counter()
                continue

            t = frame_idx / video_fps                   # video time in seconds
            detections = self.detector.detect(frame)
            matches, events = manager.update(detections, t)
            self._log_events(events)

            now = time.perf_counter()
            inst_fps = 1.0 / max(now - last_tick, 1e-6)
            fps = inst_fps if fps == 0 else 0.9 * fps + 0.1 * inst_fps   # smoothed FPS
            last_tick = now

            frame = draw_frame(frame, manager, detections, matches, fps, VIEW)
            jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, config.JPEG_QUALITY])[1].tobytes()

            status = manager.status()
            if has_zones and t >= next_snapshot:
                database.log_snapshot(self.video_name, status["occupied"], status["total"], status["occupancy_pct"])
                next_snapshot = t + SNAPSHOT_EVERY_S
            status.update(video=self.video_name, running=True, has_zones=has_zones, fps=round(fps, 1),
                          people=len(detections), video_time=round(t, 1),
                          video_length=round(n_frames / video_fps, 1), frame_size=size)
            with self.lock:
                self.jpeg, self.status = jpeg, status
                self.frame_id += 1

            frame_idx += 1
            # Never play faster than real time, so dwell timers match the clock in the demo.
            ahead = (wall_start + t) - time.perf_counter()
            if ahead > 0:
                self.stop_event.wait(ahead)

        if self.stop_event.is_set():                    # switched video / shutting down
            self._log_events(manager.close())
        cap.release()
        with self.lock:
            self.status["running"] = False


class WorkerManager:
    """Owns the single detector and makes sure only one worker runs at a time."""

    def __init__(self):
        self.detector = None
        self.worker = None
        self.lock = threading.Lock()

    def start(self, video_name):
        with self.lock:
            if self.detector is None:
                self.detector = PersonDetector()          # load YOLO once
            if self.worker is not None:
                self.worker.stop()                        # clean stop of the old thread
            self.worker = VideoWorker(video_name, self.detector)
            self.worker.start()

    def current(self):
        return self.worker


workers = WorkerManager()


def default_video():
    """Prefer a video that already has zones drawn."""
    videos = list_videos()
    with_zones = [v for v in videos if zones_path(v).exists()]
    return (with_zones or videos or [None])[0]


# ================================================================ routes: dashboard
@app.route("/")
def index():
    worker = workers.current()
    return render_template("index.html", videos=list_videos(),
                           current=worker.video_name if worker else None,
                           poll_ms=config.STATUS_POLL_MS, view=VIEW)


@app.route("/video_feed")
def video_feed():
    """MJPEG stream: the browser shows it with a plain <img src="/video_feed">."""
    def stream():
        last_id = -1
        while True:
            worker = workers.current()
            if worker is None:
                frame_id, jpeg = -1, placeholder_jpeg("No video selected")
            else:
                frame_id, jpeg = worker.get_frame()
            if frame_id != last_id:
                last_id = frame_id
                yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpeg + b"\r\n"
            time.sleep(1.0 / config.STREAM_MAX_FPS)

    return Response(stream(), mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/api/status")
def api_status():
    worker = workers.current()
    if worker is None:
        return jsonify({"video": None, "running": False, "tables": [], "has_zones": False})
    return jsonify(worker.get_status())


@app.route("/api/select", methods=["POST"])
def api_select():
    name = (request.get_json(silent=True) or {}).get("video", "")
    resolve_video(name)
    workers.start(name)
    return jsonify({"ok": True, "video": name})


@app.route("/api/view", methods=["GET", "POST"])
def api_view():
    """Overlay toggles: {"labels": bool, "boxes": bool, "debug": bool}."""
    if request.method == "POST":
        data = request.get_json(silent=True) or {}
        for key in VIEW:
            if key in data:
                VIEW[key] = bool(data[key])
    return jsonify(VIEW)


@app.route("/upload", methods=["POST"])
def upload():
    """Save a new video into videos/. Only NEW uploads get a sanitised name."""
    file = request.files.get("video")
    if not file or not file.filename:
        abort(400, "No file uploaded")
    name = secure_filename(file.filename)
    if Path(name).suffix.lower() not in config.VIDEO_EXTENSIONS:
        abort(400, "Unsupported file type")
    dest = config.VIDEO_DIR / name
    n = 1
    while dest.exists():                             # never overwrite an existing video
        dest = config.VIDEO_DIR / f"{Path(name).stem}_{n}{Path(name).suffix}"
        n += 1
    file.save(dest)
    return redirect(url_for("zone_editor", video=dest.name))


# ================================================================ routes: zone editor
@app.route("/zones/<video>")
def zone_editor(video):
    path = resolve_video(video)
    frame = read_first_frame(path)
    if frame is None:
        abort(500, "Could not read the first frame")
    h, w = frame.shape[:2]
    return render_template("zones.html", video=video, frame_w=w, frame_h=h)


@app.route("/zones/<video>/frame.jpg")
def first_frame(video):
    frame = read_first_frame(resolve_video(video))
    if frame is None:
        abort(500)
    return Response(cv2.imencode(".jpg", frame)[1].tobytes(), mimetype="image/jpeg")


@app.route("/api/zones/<video>", methods=["GET", "POST"])
def api_zones(video):
    path = resolve_video(video)
    if request.method == "GET":
        frame = read_first_frame(path)
        size = (frame.shape[1], frame.shape[0]) if frame is not None else None
        data = load_zones(video, size)
        data["defaults"] = {"buffer": config.SEAT_BUFFER_RATIO, "max_buffer": MAX_BUFFER,
                            "match_min_score": config.MATCH_MIN_SCORE,
                            "enter_seconds": config.OCCUPY_AFTER_S, "exit_seconds": config.VACATE_AFTER_S}
        return jsonify(data)

    data = request.get_json(silent=True) or {}
    tables = []
    for t in data.get("tables", []):
        tid = str(t.get("id", "")).strip()
        poly = t.get("polygon", [])
        if tid and len(poly) >= 3:
            buffer = min(MAX_BUFFER, max(0.0, float(t.get("buffer", config.SEAT_BUFFER_RATIO))))
            tables.append({"id": tid,
                           "polygon": [[round(float(x), 1), round(float(y), 1)] for x, y in poly],
                           "buffer": round(buffer, 2)})

    # optional per-video overrides; empty / missing = use config.py
    settings = {}
    for key in OVERRIDE_KEYS:
        value = (data.get("settings") or {}).get(key)
        if value not in (None, ""):
            settings[key] = max(0.0, float(value))

    frame_size = data.get("frame_size")
    if not frame_size:                               # fall back to the real video size
        frame = read_first_frame(path)
        frame_size = [frame.shape[1], frame.shape[0]]
    save_zones(video, frame_size, tables, settings)

    worker = workers.current()
    if worker is not None and worker.video_name == video:
        workers.start(video)                          # reload the zones in the running worker
    return jsonify({"ok": True, "saved": len(tables), "file": zones_path(video).name})


@app.route("/api/seating_areas", methods=["POST"])
def api_seating_areas():
    """Zone editor preview: the buffered seating area of each table (same shapely code as the app)."""
    areas = []
    for t in (request.get_json(silent=True) or {}).get("tables", []):
        poly = t.get("polygon", [])
        if len(poly) < 3:
            areas.append([])
            continue
        buffer = min(MAX_BUFFER, max(0.0, float(t.get("buffer", config.SEAT_BUFFER_RATIO))))
        areas.append(polygon_rings(seating_area(poly, buffer)))
    return jsonify({"areas": areas})


# ================================================================ routes: analytics
@app.route("/analytics")
def analytics():
    worker = workers.current()
    logged = database.logged_videos()
    current = request.args.get("video") or (worker.video_name if worker else None)
    if current not in logged and logged:
        current = logged[0]
    return render_template("analytics.html", videos=logged, current=current)


@app.route("/api/analytics")
def api_analytics():
    video = request.args.get("video", "")
    return jsonify({
        "video": video,
        "occupancy": database.occupancy_over_time(video),
        "tables": database.table_stats(video),
        "events": database.recent_events(video),
    })


# ================================================================ main
if __name__ == "__main__":
    database.init_db()
    first = default_video()
    if first:
        print(f"Starting with video: {first}")
        workers.start(first)
    print(f"Open http://{config.HOST}:{config.PORT}")
    app.run(host=config.HOST, port=config.PORT, threaded=True, debug=False, use_reloader=False)
