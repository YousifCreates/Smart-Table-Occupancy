# Smart Restaurant Table Occupancy Detection

A Flask web app that watches CCTV-style restaurant video and shows, live, which tables are
**occupied** and which are **vacant**, how many people sit at each table and how long they have
been there. It uses **YOLO26m** (person detection) + **ByteTrack** (tracking) + manually drawn table zones.

University Computer Vision project – Phase 1 (occupancy) + Phase 2 scaffold (cleanliness fine-tuning).

---

## Pipeline

```
video ──► detection ──► tracking ──► zone matching ──► smoothing ──► dashboard
          YOLO26m       ByteTrack     seating areas       state        Flask + MJPEG
          person only   track IDs     polygon test        machine      + SQLite log
```

1. **Video** – a background thread reads the selected video frame by frame and loops it for the demo.
2. **Detection** – `yolo26m.pt`, `imgsz=1280`, class 0 (person) only, `conf=0.35`, FP16 on the GPU.
   The medium model at 1280 px is needed: yolo26n missed many seated people.
3. **Tracking** – ByteTrack (`model.track(..., persist=True)`) gives every person a stable ID, so
   the people count per table is the number of *unique* IDs.
4. **Zone matching** (`occupancy.py`) – tables are polygons drawn by hand on the **tabletop**
   (COCO "dining table" detection was unreliable from CCTV angles). Guests sit *around* the
   table, so each table gets a **seating area** = the tabletop polygon grown outward
   (shapely `buffer`) by `buffer × shorter side of the table` (default 50 %, adjustable per table).

   ```
   score = area(person box ∩ seating area) / area(person box)
   ```

   Each person is assigned to the **single** table with the highest score, and only if
   `score ≥ MATCH_MIN_SCORE` (0.15), so nobody is counted at two neighbouring tables.
5. **Stationary check + smoothing** – every track ID keeps a 2-second position history.
   A person is **stationary** if their box centre moved less than 0.15 × box height in the last 2 s.
   Per-table state machine in **video time**:
   - VACANT → OCCUPIED when someone has been in the seating area for **≥ 2 s** *and* at least one
     of them is **stationary**, so people walking past never occupy a table
   - OCCUPIED → VACANT only after **nobody** (still or moving) has been in the seating area for **≥ 5 s**,
     so guests shifting in their seats or brief detection drop-outs don't free the table

   Arrival and departure times are back-dated to the first/last time a person was seen.
6. **Dashboard** – annotated MJPEG stream (green/red zones, labels like `T1 · Occupied · 03:12`,
   person IDs, FPS), status cards updated every second, and analytics charts from SQLite.

## Project structure

```
app.py            Flask routes + background video worker + drawing
config.py         every setting (model, imgsz, conf, thresholds, paths, colours)
detector.py       YOLO26 + ByteTrack → person detections with track IDs
occupancy.py      zone files, seating areas, stationary check, person→table matching, state machine
database.py       SQLite logging (occupancy.db) + analytics queries
templates/        base.html, index.html (dashboard), zones.html (editor), analytics.html
static/css, js    dark theme + dashboard / zone editor / Chart.js analytics
zones/            one JSON per video: zones/<video_stem>.json
videos/           input videos
outputs/          annotated videos from the notebook
tests/            unit tests for the occupancy logic (fake detections)
test.ipynb        detection experiments + yolo26n vs yolo26m comparison
train/            Phase 2: train.py, evaluate.py, README.md (fine-tuning scaffold)
requirements.txt  Python packages (install PyTorch with CUDA separately)
```

## Setup

Requirements: Python 3.10, an NVIDIA GPU with CUDA (tested on an RTX 3050 Laptop 6 GB, Linux).

```bash
git clone https://github.com/YousifCreates/Smart-Table-Occupancy.git
cd Smart-Table-Occupancy
python3.10 -m venv venv && source venv/bin/activate

# 1) PyTorch with CUDA: install it FIRST from https://pytorch.org
#    (choose your OS / CUDA version there; tested with torch 2.11.0+cu128)
# 2) everything else
pip install -r requirements.txt
```

- **Model weights:** `yolo26m.pt` (used by the app) and `yolo26n.pt` are currently included in the
  repository. If they are missing, Ultralytics **downloads them automatically** on first run into the
  project folder (`train/train.py` downloads `yolo26s.pt` the same way).
- **Videos:** the demo videos are currently included in `videos/`. To use your own, put fixed-camera
  videos (`.mp4`, `.avi`, `.mov`, `.mkv`) into `videos/` or use **Upload video** on the dashboard.
- Chart.js and the Inter font load from a CDN. Without internet the app still works, but the
  analytics charts won't show.
- No GPU? Set `DEVICE = "cpu"` and `HALF = False` in `config.py` (much slower).

## Run

```bash
python app.py
```

Open **http://127.0.0.1:5000**. It's a single-user local app with no login.

- **Dashboard (`/`)** – choose a video from the dropdown (this stops the old worker thread and
  starts a new one), watch the live feed, table cards and the occupancy summary.
- **Upload video** – adds a file to `videos/`. New uploads get a safe file name
  (`secure_filename`), existing videos are never renamed or overwritten.
- **Analytics (`/analytics`)** – occupancy % over time, average dwell time per table,
  table turnover (number of seatings) and the latest state changes.
- **`/api/status`** – the JSON the dashboard polls every second.

Main demo videos: `PICKPOCKET PARIS CAFE.mp4` and `your_video.mp4`.
`Police Searching … Wallets.mp4` is a compilation that switches cameras, so fixed zones
won't stay aligned on it. Zones only make sense for a fixed camera.

## Drawing table zones

1. On the dashboard pick a video and click **Edit zones** (or open `/zones/<video name>`).
   A video without zones shows a prompt that links to the editor.
2. The first frame of the video is shown. **Click** around the **tabletop** to add points.
3. Close the polygon by clicking the first point, pressing **Enter** or clicking **Close polygon**.
   The name field auto-fills (`T1`, `T2`, …), and you can type your own before closing.
4. Adjust the **seating buffer** slider (0–150 % of the table's shorter side) for the selected table.
   The **dashed amber outline** shows the seating area live. It should cover the chairs where
   guests sit, but not the walkway, the bar or the next table's chairs.
5. **Ctrl+Z / Undo** removes the last point (or the last table), **Esc** cancels the current
   polygon, and **Delete selected** removes the table selected in the list.
6. *Optional:* **Video settings** override `match_min_score`, `enter_seconds` and `exit_seconds`
   for this video only (leave empty to use `config.py`).
7. Click **Save zones**. The file `zones/<video_stem>.json` is written and the running video
   reloads the zones immediately.

Zone file format (coordinates are in the original video resolution; the editor converts
from the on-screen canvas size). `buffer` and the three overrides are optional. Old files
without them use the defaults.

```json
{"frame_size": [854, 480],
 "tables": [{"id": "T1", "polygon": [[515, 185], [780, 190], [780, 310], [510, 310]], "buffer": 0.6}],
 "enter_seconds": 3.0}
```

### Dashboard overlay toggles

- **Labels** – table labels (`T1 · Occupied · 03:12`), placed at the zone centroid and shifted
  automatically when they would overlap.
- **Boxes** – person boxes with track IDs.
- **Debug** – draws every seating area (dashed), each person's `#id · table · score`
  (`-` = no table reached the minimum score) and a marker: ● still / ○ moving.
  Use it to tune the buffers.

Small videos (e.g. 352×288) are upscaled to 960 px wide **for display only**, so the text stays
readable. Detection always runs on the original frames.

## Configuration (`config.py`)

| Setting | Default | Meaning |
|---|---|---|
| `IMGSZ` | 1280 | inference size (large = finds small/background people) |
| `CONF` | 0.35 | detection confidence (0.2 gave false detections) |
| `SEAT_BUFFER_RATIO` | 0.5 | default seating buffer (× shorter side of the table) |
| `MATCH_MIN_SCORE` | 0.15 | min. fraction of the person box inside the seating area |
| `STATIONARY_WINDOW_S` | 2.0 | time window of the stationary check |
| `STATIONARY_MAX_MOVE` | 0.15 | max. movement (× box height) to count as stationary |
| `OCCUPY_AFTER_S` | 2.0 | seconds of (stationary) presence before a table becomes OCCUPIED |
| `VACATE_AFTER_S` | 5.0 | seconds of absence before a table becomes VACANT |
| `DISPLAY_MIN_WIDTH` | 960 | small videos are upscaled to this width for display |
| `LOOP_VIDEO` | True | restart the video at the end |

## Tests

```bash
python -m unittest discover -s tests -v
```

These use fake detections (no GPU): a guest seated beside the tabletop → OCCUPIED after 2 s,
people walking or strolling past → stay VACANT, a guest shifting in their seat or briefly occluded →
stays OCCUPIED, best-table assignment, minimum score, zone files with/without buffer and overrides.

## Database (`occupancy.db`)

- `events` – every state change: `table_id, video, old_state, new_state, timestamp, video_time, duration`
  (`duration` = seconds spent in the old state, so OCCUPIED→VACANT rows hold the dwell time).
  When the video loops or is switched, open OCCUPIED periods are closed and logged.
- `snapshots` – overall occupancy % every 5 s (used for the "occupancy over time" chart).

Delete `occupancy.db` to reset the analytics.

## Performance (RTX 3050 Laptop 6 GB)

From `test.ipynb` (`PICKPOCKET PARIS CAFE.mp4`, 300 frames, person class, imgsz 1280, FP32):

| Model | Avg inference | FPS | Persons / frame |
|---|---|---|---|
| yolo26n | 10.2 ms | ~98 | 3.20 |
| yolo26m | 52.9 ms | ~19 | 6.03 |

yolo26m finds almost twice as many people (mostly seated or background guests). With FP16 and
tracking inside the app it reaches about **25–30 FPS** at 854×480. Playback is capped at the
video's own frame rate.

## Limitations

- Fixed camera only: zones are drawn on the first frame.
- No "needs cleaning" state yet: cups/plates aren't detected from CCTV distance →
  see `train/README.md` for the Phase 2 plan (🟡 NEEDS_CLEANING).
- Someone standing **still** inside a seating area for 2 s (a waiter taking an order, a person
  waiting at the bar) can still occupy a table. Keep seating areas away from the bar and
  walkways, or raise `enter_seconds` for that video.

## Phase 2

See [`train/README.md`](train/README.md): fine-tuning `yolo26s` on the Roboflow
"restraunt_zal" dataset (Table_busy / Table_clean / Table_dirty), evaluation against
pretrained YOLO26m, and how to add the NEEDS_CLEANING state to this app.
