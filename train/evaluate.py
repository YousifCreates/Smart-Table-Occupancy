"""
evaluate.py - evaluate the fine-tuned model and compare it with pretrained YOLO26m.

Run: python train/evaluate.py [--weights runs/train/restaurant/weights/best.pt]

Reports mAP50, mAP50-95, precision, recall and FPS on the validation set.

Fair comparison
---------------
Pretrained YOLO26m only knows COCO classes, so it cannot output
Table_busy / Table_clean / Table_dirty. The comparison is therefore done as
CLASS-AGNOSTIC "table" detection:
  * fine-tuned: all three Table_* classes merged into one "table" class
  * YOLO26m: scored on the same images with every label rewritten to COCO
    class 60 "dining table", and only its dining-table predictions kept
The fine-tuned model is also reported per class (the real 3-class task).
"""
import argparse
import json

from ultralytics import YOLO

from common import RUN_NAME, RUNS_DIR, make_baseline_yaml, make_data_yaml

COCO_DINING_TABLE = 60


def evaluate(weights, data, imgsz, split, **kwargs):
    """Run Ultralytics validation and return a dict of the headline metrics."""
    model = YOLO(weights)
    m = model.val(data=data, imgsz=imgsz, split=split, batch=8, device=0, plots=False, verbose=False, **kwargs)
    speed = m.speed                                   # ms per image
    ms = speed["preprocess"] + speed["inference"] + speed["postprocess"]
    return {
        "mAP50": m.box.map50,
        "mAP50-95": m.box.map,
        "precision": m.box.mp,
        "recall": m.box.mr,
        "inference_ms": speed["inference"],
        "FPS": 1000 / ms if ms else 0.0,
        "per_class": {m.names[c]: {"mAP50": float(m.box.class_result(i)[2]),
                                   "mAP50-95": float(m.box.class_result(i)[3])}
                      for i, c in enumerate(m.box.ap_class_index)},
    }


def print_table(rows):
    print(f"\n{'Model':<38}{'mAP50':>8}{'mAP50-95':>10}{'P':>8}{'R':>8}{'FPS':>8}")
    print("-" * 80)
    for name, r in rows:
        print(f"{name:<38}{r['mAP50']:>8.3f}{r['mAP50-95']:>10.3f}{r['precision']:>8.3f}"
              f"{r['recall']:>8.3f}{r['FPS']:>8.1f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--weights", default=str(RUNS_DIR / RUN_NAME / "weights" / "best.pt"))
    parser.add_argument("--baseline", default="yolo26m.pt", help="pretrained COCO model to compare against")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--split", default="val")
    args = parser.parse_args()

    data = str(make_data_yaml())

    # 1) fine-tuned model on the real 3-class task
    ft = evaluate(args.weights, data, args.imgsz, args.split)
    # 2) fine-tuned, classes merged ("is there a table here?")
    ft_agn = evaluate(args.weights, data, args.imgsz, args.split, single_cls=True)
    # 3) pretrained YOLO26m: same images, labels mapped to COCO "dining table"
    baseline_yaml = make_baseline_yaml(YOLO(args.baseline).names, COCO_DINING_TABLE, split=args.split)
    base = evaluate(args.baseline, str(baseline_yaml), args.imgsz, "val", classes=[COCO_DINING_TABLE])

    print("\n=== Fine-tuned model, 3 classes ===")
    print_table([("fine-tuned (3 classes)", ft)])
    for cls, r in ft["per_class"].items():
        print(f"   {cls:<20} mAP50 {r['mAP50']:.3f}   mAP50-95 {r['mAP50-95']:.3f}")

    print("\n=== Class-agnostic table detection (fair comparison) ===")
    print_table([("fine-tuned yolo26s (tables merged)", ft_agn),
                 (f"pretrained {args.baseline} (dining table)", base)])

    out = RUNS_DIR / "eval_results.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"fine_tuned": ft, "fine_tuned_agnostic": ft_agn, "baseline_agnostic": base},
                              indent=2, default=float))
    print(f"\nSaved: {out}")


if __name__ == "__main__":
    main()
