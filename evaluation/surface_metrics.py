"""HD95 and mean surface distance (MSD) on NEPTUNE, tissue-footprint setting.

Valid region = tissue mask OR class ground truth (as in evaluate_neptune.py).
Surfaces are 4-connected boundary pixels; surface pixels next to the edge of the valid
region are ignored so that the region border does not create artificial contours.
Distances from both directions are pooled: HD95 = 95th percentile, MSD = mean
(pixels, native 40x ROI resolution). ROIs with an empty prediction or GT are listed
but excluded from the averages.

  python evaluation/surface_metrics.py --data-root data/NEPTUNE \
      --pred-root runs/neptune/pact_uni/run1/results --output eval/neptune/pact_uni/run1
"""
import argparse
import csv
import math
import statistics
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate_neptune import CLASSES, binary, tissue_path, write_csv  # noqa: E402

STRUCTURE = ndimage.generate_binary_structure(2, 1)


def surface(mask, valid_interior):
    edge = mask & ~ndimage.binary_erosion(mask, structure=STRUCTURE, border_value=0)
    edge &= valid_interior
    return edge


def distances(gt, pred, tissue):
    if gt.shape != pred.shape or gt.shape != tissue.shape:
        raise ValueError(f"GT/prediction/tissue shapes differ: {gt.shape}, {pred.shape}, {tissue.shape}")

    valid = tissue | gt
    valid_pixels = int(np.count_nonzero(valid))
    gt_positive = int(np.count_nonzero(gt))
    pred &= valid
    pred_positive = int(np.count_nonzero(pred))

    if not gt_positive and not pred_positive:
        return (valid_pixels, gt_positive, pred_positive, 0, 0,
                math.nan, math.nan, math.nan, "both_empty")
    if not gt_positive:
        return (valid_pixels, gt_positive, pred_positive, 0, 0,
                math.nan, math.nan, math.nan, "empty_gt")
    if not pred_positive:
        return (valid_pixels, gt_positive, pred_positive, 0, 0,
                math.nan, math.nan, math.nan, "empty_prediction")

    # Restrict work to the valid-region bounding box. One EDT is held at a time.
    rows = np.flatnonzero(np.any(valid, axis=1))
    cols = np.flatnonzero(np.any(valid, axis=0))
    region = np.s_[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1]
    valid = valid[region]
    gt = gt[region]
    pred = pred[region]
    valid_interior = ndimage.binary_erosion(
        valid, structure=STRUCTURE, border_value=0
    )

    gt_surface = surface(gt, valid_interior)
    pred_surface = surface(pred, valid_interior)
    gt_boundary = int(np.count_nonzero(gt_surface))
    pred_boundary = int(np.count_nonzero(pred_surface))
    if not gt_boundary or not pred_boundary:
        return (valid_pixels, gt_positive, pred_positive, gt_boundary, pred_boundary,
                math.nan, math.nan, math.nan, "no_valid_surface")

    # Symmetric directed surface distances, matching the existing contour
    # definition. This yields HD95, maximum Hausdorff surface distance, and MSD.
    gt_distance = ndimage.distance_transform_edt(~gt_surface)
    pred_to_gt = gt_distance[pred_surface]
    del gt_distance
    pred_distance = ndimage.distance_transform_edt(~pred_surface)
    gt_to_pred = pred_distance[gt_surface]
    del pred_distance
    both_directions = np.concatenate((pred_to_gt, gt_to_pred))
    return (
        valid_pixels, gt_positive, pred_positive, gt_boundary, pred_boundary,
        float(np.percentile(both_directions, 95)),
        float(np.max(both_directions)),
        float(np.mean(both_directions)),
        "ok",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--pred-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tissue-dir", type=Path, help="Default: <data-root>/test_tissue")
    args = parser.parse_args()
    tissue_root = args.tissue_dir or args.data_root / "test_tissue"
    rows = []
    for class_id, name in enumerate(CLASSES):
        for gt_path in sorted((args.data_root / "test_gt" / f"{class_id}_0").glob("*_mask*.png")):
            stem = gt_path.name.split("_mask", 1)[0]
            tissue = tissue_path(tissue_root, class_id, stem)
            pred_path = (args.pred_root / f"{class_id}_0" / stem / "foreground"
                         / f"{stem}_fg_task{class_id}.png")
            if tissue is None or not pred_path.is_file():
                continue
            values = distances(binary(gt_path), binary(pred_path), binary(tissue))
            rows.append(dict(Class=name, ROI=stem, HD95=values[5], MSD=values[7], Status=values[8]))
        print(f"{name}: done", flush=True)
    write_csv(args.output / "surface" / "per_roi.csv", rows)
    summary = []
    for name in CLASSES:
        ok = [r for r in rows if r["Class"] == name and r["Status"] == "ok"]
        if ok:
            summary.append(dict(Class=name, ROIs=len(ok),
                                HD95=statistics.mean(r["HD95"] for r in ok),
                                MSD=statistics.mean(r["MSD"] for r in ok)))
    if not summary:
        raise SystemExit("No ROI with a non-empty prediction and ground truth")
    summary.append(dict(Class="MACRO_AVERAGE", ROIs=sum(r["ROIs"] for r in summary),
                        HD95=statistics.mean(r["HD95"] for r in summary),
                        MSD=statistics.mean(r["MSD"] for r in summary)))
    write_csv(args.output / "surface" / "summary.csv", summary)
    for row in summary:
        print(f"  {row['Class']:<14} HD95={row['HD95']:.1f}  MSD={row['MSD']:.1f}  (n={row['ROIs']})")


if __name__ == "__main__":
    main()
