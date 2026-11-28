"""
detector.py - YOLO26 person detection + ByteTrack tracking.

PersonDetector.detect(frame) returns a list of person detections, each with a
stable track ID so the same person keeps the same number across frames.
"""
from ultralytics import YOLO

import config


class PersonDetector:
    def __init__(self, model_path=config.MODEL_PATH):
        self.model = YOLO(str(model_path))

    def detect(self, frame):
        """
        Run detection + tracking on one BGR frame.

        Returns: list of dicts
            {"track_id": int, "box": (x1, y1, x2, y2), "conf": float}
        Boxes that the tracker has not confirmed yet (no ID) are skipped.
        """
        results = self.model.track(
            frame,
            persist=True,                 # keep tracker state between calls
            tracker=config.TRACKER,
            imgsz=config.IMGSZ,
            conf=config.CONF,
            classes=config.CLASSES,
            device=config.DEVICE,
            # FP16 inference. Ultralytics 8.4 renamed `half=True` to `quantize=16`.
            quantize=16 if config.HALF else None,
            verbose=False,
        )
        boxes = results[0].boxes
        if boxes is None or boxes.id is None:   # no tracked people in this frame
            return []

        xyxy = boxes.xyxy.cpu().numpy()
        ids = boxes.id.int().cpu().tolist()
        confs = boxes.conf.cpu().tolist()
        return [
            {"track_id": tid, "box": tuple(float(v) for v in b), "conf": float(c)}
            for b, tid, c in zip(xyxy, ids, confs)
        ]

    def reset(self):
        """Forget all tracks (call when the video loops or changes)."""
        predictor = self.model.predictor
        if predictor is not None and getattr(predictor, "trackers", None):
            for tracker in predictor.trackers:
                tracker.reset()


# Quick self-test: python detector.py
if __name__ == "__main__":
    import time
    import cv2

    video = sorted(p for p in config.VIDEO_DIR.iterdir() if p.suffix.lower() in config.VIDEO_EXTENSIONS)[0]
    cap = cv2.VideoCapture(str(video))
    det = PersonDetector()
    for i in range(30):
        ok, frame = cap.read()
        if not ok:
            break
        t = time.perf_counter()
        people = det.detect(frame)
        ms = (time.perf_counter() - t) * 1000
        if i % 10 == 9:
            print(f"frame {i}: {len(people)} people, ids={[p['track_id'] for p in people]}, {ms:.0f} ms")
    det.reset()
    ok, frame = cap.read()
    print("after reset ids:", [p["track_id"] for p in det.detect(frame)])
    cap.release()
