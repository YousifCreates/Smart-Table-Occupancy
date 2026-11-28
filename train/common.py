"""
common.py - shared helpers for train.py and evaluate.py.

Roboflow YOLO exports ship a data.yaml whose train/val paths are relative
("../train/images") and often break depending on where you run from.
make_data_yaml() writes a fixed copy with absolute paths into train/.
"""
import shutil
from pathlib import Path

import yaml

PROJECT_DIR = Path(__file__).resolve().parent.parent          # project root
DATASET_DIR = PROJECT_DIR / "datasets" / "restaurant"         # Roboflow "restraunt_zal" export (YOLO format)
RUNS_DIR = PROJECT_DIR / "runs" / "train"
RUN_NAME = "restaurant"
FIXED_YAML = Path(__file__).resolve().parent / "restaurant.yaml"
BASELINE_DIR = Path(__file__).resolve().parent / "_baseline_view"   # generated, safe to delete


def make_data_yaml(dataset_dir=DATASET_DIR, out_path=FIXED_YAML):
    """Create train/restaurant.yaml pointing at the dataset folders with absolute paths."""
    dataset_dir = Path(dataset_dir).resolve()
    src = dataset_dir / "data.yaml"
    if not src.exists():
        raise FileNotFoundError(
            f"{src} not found. Download 'restraunt_zal' from Roboflow Universe in YOLO format "
            f"and extract it into {dataset_dir} (see train/README.md).")

    data = yaml.safe_load(src.read_text())

    def split(*names):
        # Roboflow uses train/, valid/, test/ folders, each with images/ and labels/
        for name in names:
            if (dataset_dir / name / "images").is_dir():
                return f"{name}/images"
        return None

    fixed = {
        "path": str(dataset_dir),
        "train": split("train"),
        "val": split("valid", "val"),
        "test": split("test"),
        "names": data["names"],
    }
    if fixed["train"] is None or fixed["val"] is None:
        raise FileNotFoundError(f"Expected {dataset_dir}/train/images and {dataset_dir}/valid/images")
    if fixed["test"] is None:
        del fixed["test"]

    out_path.write_text(yaml.safe_dump(fixed, sort_keys=False))
    return out_path


def make_baseline_yaml(coco_names, class_id, data_yaml=FIXED_YAML, split="val", out_dir=BASELINE_DIR):
    """
    Build a copy of the val split that a COCO-pretrained model can be scored on:
    images are symlinks to the originals, every label is rewritten to COCO
    class `class_id` (60 = dining table), and `names` are the 80 COCO names.
    (Ultralytics' `classes=` filter also drops labels of other classes, so the
    labels must carry the COCO id for the comparison to work.)
    """
    data = yaml.safe_load(Path(data_yaml).read_text())
    img_dir = Path(data["path"]) / data[split]
    lbl_dir = img_dir.parent / "labels"

    shutil.rmtree(out_dir, ignore_errors=True)
    (out_dir / "images").mkdir(parents=True)
    (out_dir / "labels").mkdir()
    for img in img_dir.iterdir():
        if not img.is_file():
            continue
        (out_dir / "images" / img.name).symlink_to(img.resolve())
        src = lbl_dir / f"{img.stem}.txt"
        lines = src.read_text().splitlines() if src.exists() else []
        remapped = [" ".join([str(class_id)] + ln.split()[1:]) for ln in lines if ln.strip()]
        (out_dir / "labels" / f"{img.stem}.txt").write_text("\n".join(remapped) + "\n" if remapped else "")

    out_yaml = out_dir / "baseline.yaml"
    names = [coco_names[i] for i in range(len(coco_names))]
    out_yaml.write_text(yaml.safe_dump({"path": str(out_dir), "train": "images", "val": "images",
                                        "names": names}, sort_keys=False))
    return out_yaml
