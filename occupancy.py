"""
occupancy.py - table zones, person-to-table matching and the per-table state machine.

Pipeline for every frame:
    person detections (with track IDs)
        -> update each person's short position history (stationary or moving?)
        -> assign each person to at most ONE table, using the table's SEATING AREA
        -> update each table's state machine (time smoothing)
        -> return state-change events (logged to SQLite by app.py)

Seating area
    Zones are drawn on the tabletop, but guests sit AROUND the table, so their
    boxes are often completely outside the tabletop polygon. Each table therefore
    gets a seating area = tabletop polygon grown outward (shapely buffer) by
        buffer_ratio * shorter side of the table.

Matching
    score = area(person box ∩ seating area) / area(person box)
    A person goes to the single table with the highest score, if score >= MATCH_MIN_SCORE.

State machine (times are in VIDEO seconds)
    VACANT   -> OCCUPIED  when the seating area has had someone in it for >= enter_seconds
                          AND at least one of those people is STATIONARY
                          (people walking past never occupy a table)
    OCCUPIED -> VACANT    when nobody (moving or still) has been in the seating area
                          for >= exit_seconds (small movements never free a table)
"""
import json
import math
from collections import deque
from pathlib import Path

from shapely.geometry import MultiPolygon, Polygon, box as shapely_box

import config

VACANT = "VACANT"
OCCUPIED = "OCCUPIED"

# A short gap in detections (missed frame, occlusion) while a table is VACANT
# should not restart the "person present" timer.
PRESENCE_GRACE_S = 0.5
# Tolerance for frame timing when checking "observed for the whole window".
TIME_EPS = 0.05

# Optional per-video settings that may appear at the top level of a zone JSON file.
OVERRIDE_KEYS = ("match_min_score", "enter_seconds", "exit_seconds")


# ================================================================ zone files
def zones_path(video_name):
    """zones/<video_stem>.json  (spaces in the name are kept as-is)."""
    return config.ZONES_DIR / f"{Path(video_name).stem}.json"


def load_zones(video_name, frame_size=None):
    """
    Load the zone file of a video. Always returns a dict:
        {"frame_size": [W, H] or None,
         "tables":   [{"id", "polygon", "buffer"}, ...],     ([] if no file)
         "settings": {per-video overrides that are present}}

    Old files without "buffer" get the default SEAT_BUFFER_RATIO.
    If frame_size (W, H) differs from the size the zones were drawn on,
    the polygons are scaled so they still line up with the video.
    (The buffer is a ratio of the table size, so it needs no scaling.)
    """
    path = zones_path(video_name)
    if not path.exists():
        return {"frame_size": list(frame_size) if frame_size else None, "tables": [], "settings": {}}
    data = json.loads(path.read_text())

    tables = []
    for t in data.get("tables", []):
        tables.append({"id": str(t["id"]),
                       "polygon": [[float(x), float(y)] for x, y in t["polygon"]],
                       "buffer": float(t.get("buffer", config.SEAT_BUFFER_RATIO))})

    drawn_size = data.get("frame_size")
    if frame_size and drawn_size:
        sx, sy = frame_size[0] / drawn_size[0], frame_size[1] / drawn_size[1]
        if abs(sx - 1) > 1e-6 or abs(sy - 1) > 1e-6:
            for t in tables:
                t["polygon"] = [[x * sx, y * sy] for x, y in t["polygon"]]

    settings = {k: float(data[k]) for k in OVERRIDE_KEYS if data.get(k) is not None}
    return {"frame_size": list(frame_size or drawn_size or []) or None, "tables": tables, "settings": settings}


def save_zones(video_name, frame_size, tables, settings=None):
    """Write zones/<video_stem>.json. `settings` holds optional per-video overrides."""
    config.ZONES_DIR.mkdir(exist_ok=True)
    data = {"frame_size": list(frame_size), "tables": tables}
    for k in OVERRIDE_KEYS:
        if settings and settings.get(k) is not None:
            data[k] = settings[k]
    zones_path(video_name).write_text(json.dumps(data, indent=2))


# ================================================================ geometry
def shorter_side(poly):
    """Shorter side of the polygon's minimum rotated bounding rectangle (pixels)."""
    rect = poly.minimum_rotated_rectangle
    if not isinstance(rect, Polygon):          # degenerate polygon (line / point)
        return 0.0
    (x0, y0), (x1, y1), (x2, y2) = list(rect.exterior.coords)[:3]
    return min(math.hypot(x1 - x0, y1 - y0), math.hypot(x2 - x1, y2 - y1))


def seating_area(points, buffer_ratio):
    """Tabletop polygon grown outward by buffer_ratio * shorter side."""
    poly = Polygon(points).buffer(0)           # buffer(0) repairs self-crossing polygons
    dist = buffer_ratio * shorter_side(poly)
    return poly.buffer(dist) if dist > 0 else poly


def polygon_rings(geom):
    """Exterior rings of a (Multi)Polygon as lists of [x, y] - for drawing / JSON."""
    parts = geom.geoms if isinstance(geom, MultiPolygon) else [geom]
    return [[[round(x, 1), round(y, 1)] for x, y in p.exterior.coords] for p in parts if not p.is_empty]


# ================================================================ stationary check
class TrackHistory:
    """Remembers where each track ID was during the last few seconds."""

    def __init__(self):
        self.tracks = {}                      # track_id -> deque of (t, cx, cy, box_height)

    def update(self, detections, t):
        keep = config.STATIONARY_WINDOW_S + 1.0
        for det in detections:
            x1, y1, x2, y2 = det["box"]
            hist = self.tracks.setdefault(det["track_id"], deque())
            hist.append((t, (x1 + x2) / 2, (y1 + y2) / 2, y2 - y1))
            while hist and hist[0][0] < t - keep:
                hist.popleft()
        # forget tracks that disappeared a while ago
        for tid in [tid for tid, h in self.tracks.items() if h[-1][0] < t - keep]:
            del self.tracks[tid]

    def is_stationary(self, track_id, t):
        """
        True if the box centre moved less than STATIONARY_MAX_MOVE * box height
        during the last STATIONARY_WINDOW_S seconds. A track that has not been
        observed for the whole window yet counts as NOT stationary.
        """
        window = config.STATIONARY_WINDOW_S
        hist = [e for e in self.tracks.get(track_id, ()) if e[0] >= t - window - TIME_EPS]
        if not hist or t - hist[0][0] < window - TIME_EPS:
            return False
        _, cx, cy, h = hist[-1]
        max_move = max(math.hypot(cx - x, cy - y) for _, x, y, _ in hist)
        return max_move < config.STATIONARY_MAX_MOVE * h


# ================================================================ tables
class Table:
    """One table zone, its seating area and its smoothed occupancy state."""

    def __init__(self, table_id, polygon, buffer_ratio=None):
        self.id = table_id
        self.points = [[float(x), float(y)] for x, y in polygon]
        self.buffer = config.SEAT_BUFFER_RATIO if buffer_ratio is None else float(buffer_ratio)
        self.poly = Polygon(self.points).buffer(0)
        self.seat_area = seating_area(self.points, self.buffer)
        self.seat_rings = polygon_rings(self.seat_area)          # for debug drawing

        self.state = VACANT
        self.state_since = 0.0        # video time the current state started
        self.pending_since = None     # VACANT: when someone first appeared in the seating area
        self.last_seen = None         # last video time someone was in the seating area
        self.occupied_since = None    # OCCUPIED: when the current guests arrived
        self.track_ids = set()        # people matched to this table in the current frame
        self.stationary_ids = set()   # ... of which are stationary

    def match_score(self, b):
        """Fraction of the person box that lies inside the seating area (0..1)."""
        bx = shapely_box(*b)
        if bx.area <= 0 or self.seat_area.is_empty:
            return 0.0
        return self.seat_area.intersection(bx).area / bx.area

    def update(self, t, enter_s, exit_s):
        """Advance the state machine to video time t. Returns an event dict or None."""
        present = len(self.track_ids) > 0
        if present:
            self.last_seen = t

        if self.state == VACANT:
            if present:
                if self.pending_since is None:
                    self.pending_since = t
                # Only a STATIONARY person can occupy a table (walkers are ignored).
                if self.stationary_ids and t - self.pending_since >= enter_s:
                    # Guests arrived when they were first seen, not 2 s later.
                    return self._change(OCCUPIED, self.pending_since)
            elif self.pending_since is not None and t - self.last_seen > PRESENCE_GRACE_S:
                self.pending_since = None
        else:  # OCCUPIED: anyone matched (still or moving) keeps it occupied
            if not present and t - self.last_seen >= exit_s:
                # Guests left when they were last seen, not 5 s later.
                return self._change(VACANT, self.last_seen)
        return None

    def _change(self, new_state, at):
        event = {
            "table_id": self.id,
            "old_state": self.state,
            "new_state": new_state,
            "video_time": at,
            "duration": max(0.0, at - self.state_since),   # time spent in the old state
        }
        self.state = new_state
        self.state_since = at
        self.pending_since = None
        self.occupied_since = at if new_state == OCCUPIED else None
        return event

    def dwell(self, t):
        """Seconds the current guests have been seated (0 if vacant)."""
        if self.state != OCCUPIED:
            return 0.0
        return max(0.0, t - self.occupied_since)

    def status(self, t):
        return {
            "id": self.id,
            "state": self.state,
            "people": len(self.track_ids),
            "stationary": len(self.stationary_ids),
            "track_ids": sorted(self.track_ids),
            "occupied_since": self.occupied_since,
            "dwell": round(self.dwell(t), 1),
            "pending": self.state == VACANT and self.pending_since is not None,
            "buffer": self.buffer,
        }


class OccupancyManager:
    """Holds all tables of one video and updates them every frame."""

    def __init__(self, zones):
        """zones: the dict from load_zones() (a plain list of tables also works)."""
        if isinstance(zones, list):
            zones = {"tables": zones}
        s = zones.get("settings", {})
        self.match_min_score = s.get("match_min_score", config.MATCH_MIN_SCORE)
        self.enter_s = s.get("enter_seconds", config.OCCUPY_AFTER_S)
        self.exit_s = s.get("exit_seconds", config.VACATE_AFTER_S)

        self.tables = [Table(t["id"], t["polygon"], t.get("buffer"))
                       for t in zones.get("tables", []) if len(t["polygon"]) >= 3]
        self.history = TrackHistory()
        self.time = 0.0

    def assign(self, detections, t):
        """
        Put each person into the single table whose seating area covers the
        largest fraction of their box (if >= match_min_score).

        Returns {track_id: {"table": id or None, "score": best score,
                            "best": best table id (even if below the minimum),
                            "stationary": bool}}  - also used by the debug view.
        """
        for table in self.tables:
            table.track_ids = set()
            table.stationary_ids = set()

        matches = {}
        for det in detections:
            tid = det["track_id"]
            best, best_score = None, 0.0
            for table in self.tables:
                score = table.match_score(det["box"])
                if score > best_score:
                    best, best_score = table, score
            stationary = self.history.is_stationary(tid, t)
            matched = best is not None and best_score >= self.match_min_score
            if matched:
                best.track_ids.add(tid)
                if stationary:
                    best.stationary_ids.add(tid)
            matches[tid] = {"table": best.id if matched else None,
                            "best": best.id if best else None,
                            "score": round(best_score, 2),
                            "stationary": stationary}
        return matches

    def update(self, detections, t):
        """Process one frame at video time t. Returns (matches, list of events)."""
        self.time = t
        self.history.update(detections, t)
        matches = self.assign(detections, t)
        events = [e for e in (table.update(t, self.enter_s, self.exit_s) for table in self.tables) if e]
        return matches, events

    def close(self):
        """
        End of video: close every open OCCUPIED period so its dwell time
        is logged. Returns the closing events.
        """
        events = []
        for table in self.tables:
            if table.state == OCCUPIED:
                events.append(table._change(VACANT, table.last_seen or self.time))
        return events

    def status(self):
        tables = [table.status(self.time) for table in self.tables]
        occupied = sum(1 for t in tables if t["state"] == OCCUPIED)
        total = len(tables)
        return {
            "tables": tables,
            "occupied": occupied,
            "total": total,
            "occupancy_pct": round(100 * occupied / total, 1) if total else 0.0,
            "settings": {"match_min_score": self.match_min_score,
                         "enter_seconds": self.enter_s, "exit_seconds": self.exit_s},
        }
