"""Score saved NEPTUNE predictions in the three evaluation settings.

Each test ROI is annotated for one class, and only the predicted mask of that class is
scored. A pixel is predicted positive when its saved probability exceeds 0.5
(PNG value > 127). Settings (valid pixels):

  whole_image       every pixel of the ROI
  tissue_footprint  the ROI's tissue mask united with the class ground truth
  annotated         the ground-truth positive pixels only (precision is 1 by
                    construction, so F1 = 2R / (1 + R) reflects recall alone)

Precision, recall and F1 are computed per ROI, averaged per class over the ROIs, and
macro-averaged over the classes. Only ROIs with a tissue mask are scored, so the three
settings use the same ROIs.

Expected layout
  <data-root>/test_gt/<k>_0/<roi>_mask.png       binary ground truth of class k
  <data-root>/test_tissue/<k>_0/<roi>.png        binary tissue mask (same size)
  <pred-root>/<k>_0/<roi>/foreground/<roi>_fg_task<k>.png
       (the "results" folder written by src/predict_neptune_*.py)

Output: <output>/<setting>/per_roi.csv and <output>/<setting>/summary.csv

  python evaluation/evaluate_neptune.py --data-root data/NEPTUNE \
      --pred-root runs/neptune/pact_uni/run1/results --output eval/neptune/pact_uni/run1
"""
import argparse
import csv
import statistics
from pathlib import Path

import numpy as np
from PIL import Image

CLASSES = ("DT", "GLOM", "PT", "VES", "PTC")
SETTINGS = ("whole_image", "tissue_footprint", "annotated")


def binary(path):
    with Image.open(path) as image:
        return np.asarray(image.convert("L")) > 127


def tissue_path(root, class_id, stem):
    for name in (f"{stem}.png", f"{stem}_tissue.png", f"{stem}_mask.png"):
        path = root / f"{class_id}_0" / name
        if path.is_file():
            return path
    return None


def scores(pred, gt, valid):
    """F1, precision, recall of pred against gt within the valid pixels (None = all)."""
    if valid is not None:
        pred = pred & valid
    tp = int(np.count_nonzero(pred & gt))
    fp = int(np.count_nonzero(pred)) - tp
    fn = int(np.count_nonzero(gt)) - tp
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0
    return dict(F1=f1, Precision=precision, Recall=recall, TP=tp, FP=fp, FN=fn)


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarise(rows):
    out = []
    for name in CLASSES:
        sel = [r for r in rows if r["Class"] == name]
        if sel:
            out.append(dict(Class=name, ROIs=len(sel), **{
                m: statistics.mean(r[m] for r in sel) for m in ("F1", "Precision", "Recall")}))
    if out:
        out.append(dict(Class="MACRO_AVERAGE", ROIs=sum(r["ROIs"] for r in out), **{
            m: statistics.mean(r[m] for r in out) for m in ("F1", "Precision", "Recall")}))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--pred-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tissue-dir", type=Path, help="Default: <data-root>/test_tissue")
    args = parser.parse_args()
    tissue_root = args.tissue_dir or args.data_root / "test_tissue"

    rows = {s: [] for s in SETTINGS}
    skipped = []
    for class_id, name in enumerate(CLASSES):
        for gt_path in sorted((args.data_root / "test_gt" / f"{class_id}_0").glob("*_mask*.png")):
            stem = gt_path.name.split("_mask", 1)[0]
            tissue = tissue_path(tissue_root, class_id, stem)
            pred_path = (args.pred_root / f"{class_id}_0" / stem / "foreground"
                         / f"{stem}_fg_task{class_id}.png")
            if tissue is None or not pred_path.is_file():
                skipped.append(dict(Class=name, ROI=stem,
                                    Reason="no tissue mask" if tissue is None else "no prediction"))
                continue
            gt, pred, tissue = binary(gt_path), binary(pred_path), binary(tissue)
            if not gt.shape == pred.shape == tissue.shape:
                raise ValueError(f"Shape mismatch for {name}/{stem}")
            for setting, valid in (("whole_image", None), ("tissue_footprint", tissue | gt),
                                   ("annotated", gt)):
                rows[setting].append(dict(Class=name, ROI=stem, **scores(pred, gt, valid)))
        print(f"{name}: {len(rows['whole_image'])} ROIs scored so far", flush=True)

    for setting in SETTINGS:
        if not rows[setting]:
            raise SystemExit("No ROI could be scored; check the paths")
        write_csv(args.output / setting / "per_roi.csv", rows[setting])
        summary = summarise(rows[setting])
        write_csv(args.output / setting / "summary.csv", summary)
        print(f"\n{setting}")
        for row in summary:
            print(f"  {row['Class']:<14} F1={row['F1']:.3f}  P={row['Precision']:.3f}  "
                  f"R={row['Recall']:.3f}  (n={row['ROIs']})")
    if skipped:
        write_csv(args.output / "skipped_rois.csv", skipped)
        print(f"\n{len(skipped)} ROIs skipped (see skipped_rois.csv)")


if __name__ == "__main__":
    main()
