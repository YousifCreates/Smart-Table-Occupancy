# Phase 2 – Fine-tuning YOLO26s for table cleanliness

Phase 1 can only tell **VACANT** from **OCCUPIED**, because COCO models cannot see
cups, plates or crumbs from CCTV distance. Phase 2 trains a detector that
looks at the table itself and classifies it as busy, clean or dirty. That
lets the app add a third state: 🟡 **NEEDS_CLEANING**.

> Training has **not** been run yet. These scripts are ready to use once the dataset is in place.

## 1. Dataset

- Source: Roboflow Universe, **"restraunt_zal"**
- Classes: `Table_busy`, `Table_clean`, `Table_dirty`
- Download it manually in **YOLO** format (e.g. "YOLOv8" / "YOLO26" export) and extract it so you get:

```
datasets/restaurant/
├── data.yaml
├── train/images, train/labels
├── valid/images, valid/labels
└── test/images,  test/labels      (optional)
```

`train.py` and `evaluate.py` automatically write `train/restaurant.yaml` with absolute paths,
because the relative paths in Roboflow's `data.yaml` often break.

## 2. Train

```bash
source venv/bin/activate          # your Python environment
cd Smart-Table-Occupancy           # project root
python train/train.py
```

| Setting | Value | Why |
|---|---|---|
| base model | `yolo26s.pt` | small model: good speed/accuracy balance (downloads automatically on first run) |
| epochs | 50 | with `patience=10` it stops early if val mAP stops improving |
| imgsz | 640 | standard size, fits the GPU |
| batch | 8 | fits 6 GB VRAM (RTX 3050 Laptop) with AMP. Use 4 if you get CUDA OOM |
| amp | True | mixed-precision training: faster, less memory |
| device | 0 | GPU |

Output: `runs/train/restaurant/` holds `weights/best.pt`, `results.png` (loss/mAP curves),
`confusion_matrix.png` and the PR curves.

## 3. Evaluate

```bash
python train/evaluate.py                      # uses runs/train/restaurant/weights/best.pt
```

Reports **mAP50, mAP50-95, precision, recall and FPS** on the validation set:

1. **Fine-tuned, 3 classes**: the real task, with per-class mAP.
2. **Class-agnostic comparison with pretrained YOLO26m.** YOLO26m only knows the COCO class
   "dining table", so it can't be scored on busy/clean/dirty directly. Both models are scored on
   *"is there a table here?"*:
   - fine-tuned: the three Table_* classes are merged into one (`single_cls=True`)
   - YOLO26m: same images, every label mapped to COCO class 60 "dining table", and only
     its dining-table predictions kept. The script builds this view in `train/_baseline_view/`
     (symlinks plus rewritten labels; safe to delete).

Results are also saved to `runs/train/eval_results.json`.

## 4. Plugging the model into the app (NEEDS_CLEANING)

The idea: **a table zone that contains a `Table_dirty` detection and no person → 🟡 NEEDS_CLEANING.**

**Step 1 – config.py**

```python
TABLE_MODEL_PATH = BASE_DIR / "runs/train/restaurant/weights/best.pt"
TABLE_CONF = 0.4
TABLE_EVERY_N_FRAMES = 10      # table state changes slowly -> save GPU time
NEEDS_CLEANING = "NEEDS_CLEANING"
```

**Step 2 – detector.py**: add a second, non-tracking model.

```python
class TableDetector:
    def __init__(self):
        self.model = YOLO(str(config.TABLE_MODEL_PATH))

    def detect(self, frame):
        r = self.model.predict(frame, imgsz=640, conf=config.TABLE_CONF, device=0, verbose=False)[0]
        return [{"cls": r.names[int(c)], "box": tuple(b)} for b, c in
                zip(r.boxes.xyxy.cpu().numpy(), r.boxes.cls.cpu().tolist())]
```

**Step 3 – occupancy.py**: match each `Table_dirty` box to a zone (same shapely overlap test as
for people), then extend the state machine:

```
OCCUPIED --(no person for 5 s)--> dirty seen in zone? --yes--> NEEDS_CLEANING
                                                      --no---> VACANT
NEEDS_CLEANING --(person present >= 2 s)-----------------------> OCCUPIED
NEEDS_CLEANING --(no Table_dirty for N s, or Table_clean seen)--> VACANT
```

Use the same time smoothing as Phase 1 (for example, require `Table_dirty` in most of the last
few checks) so one wrong detection doesn't flip the state.

**Step 4 – app.py / UI**: run `TableDetector` every `TABLE_EVERY_N_FRAMES` frames in the worker,
draw NEEDS_CLEANING zones in yellow (`#FFC300`), add a yellow badge to the table cards, and log
the new state to SQLite like the others. Analytics can then also show "time until cleaned".

### Things to watch out for

- **Domain gap:** the Roboflow images may be taken from a different angle or distance than
  your CCTV videos. Check predictions on your own frames. If needed, label ~100 frames from
  your videos and fine-tune again.
- Run the table model at a lower rate than the person model, so the dashboard keeps a smooth FPS.
