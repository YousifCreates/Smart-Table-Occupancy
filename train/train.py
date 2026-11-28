"""
train.py - Phase 2: fine-tune YOLO26s on the restaurant table dataset.

Dataset : Roboflow Universe "restraunt_zal" (Table_busy, Table_clean, Table_dirty),
          YOLO format, extracted into datasets/restaurant/
Run     : python train/train.py            (from the project root)
Output  : runs/train/restaurant/weights/best.pt

Settings are chosen for a 6 GB RTX 3050 Laptop GPU.
"""
from ultralytics import YOLO

from common import RUN_NAME, RUNS_DIR, make_data_yaml

# ---------------------------------------------------------------- hyper-parameters
BASE_MODEL = "yolo26s.pt"   # small model: good accuracy/speed trade-off; downloads automatically
EPOCHS = 50
IMGSZ = 640
BATCH = 8                   # fits in 6 GB VRAM at 640 px with AMP; lower to 4 on "CUDA out of memory"
DEVICE = 0
AMP = True                  # mixed precision: faster and less memory
PATIENCE = 10               # stop early if val mAP has not improved for 10 epochs


def main():
    data_yaml = make_data_yaml()
    print(f"Using dataset config: {data_yaml}")

    model = YOLO(BASE_MODEL)    # COCO-pretrained weights -> transfer learning
    model.train(
        data=str(data_yaml),
        epochs=EPOCHS,
        imgsz=IMGSZ,
        batch=BATCH,
        device=DEVICE,
        amp=AMP,
        patience=PATIENCE,
        project=str(RUNS_DIR),
        name=RUN_NAME,
        exist_ok=True,          # re-running overwrites runs/train/restaurant instead of restaurant2, 3, ...
        workers=4,
        plots=True,             # saves loss curves, PR curves, confusion matrix
    )

    best = RUNS_DIR / RUN_NAME / "weights" / "best.pt"
    print(f"\nTraining finished. Best weights: {best}")
    print("Next: python train/evaluate.py")


if __name__ == "__main__":
    main()
