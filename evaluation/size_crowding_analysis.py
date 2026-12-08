"""Size and crowding analysis of the difference between two models on NEPTUNE.

For DT, PT and PTC, two levels are compared, from saved predictions:

  structure level  each annotated structure (8-connected GT component, >= 3 px): the
                   fraction of its pixels that is predicted (unaffected by unannotated
                   structures). Crowding = distance to the nearest other structure
                   (edge to edge, capped at --radius) or number of other structures whose
                   centroid lies in the 512x512 window centred on it.
  patch level      pixel F1 in each 512x512 tile containing a structure centroid.
                   Crowding = number of structures in the tile; size = median area.

Each model's score is averaged over its runs; the paired difference (model A - model B,
percentage points) is regressed on z-scored log size and log crowding (entered jointly,
z-scored within class; positive crowding = more crowded). 95% confidence intervals come
from --bootstrap resamples of whole ROIs.

  python evaluation/size_crowding_analysis.py --data-root data/NEPTUNE \
      --model-a runs/neptune/pact_uni/run{1,2,3}/results \
      --model-b runs/neptune/omniseg/run{1,2,3}/results --output eval/crowding/pact_uni_vs_omniseg
"""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

CLASSES = ("DT", "GLOM", "PT", "VES", "PTC")
CROWD_CLASSES = {"DT": 0, "PT": 2, "PTC": 4}
TILE = 512
MIN_AREA = 3


def binary(path, shape):
    with Image.open(path) as image:
        array = np.asarray(image.convert("L")) > 127
    if array.shape != shape:
        raise ValueError(f"Shape mismatch: {path}")
    return array


def tile_starts(size):
    return np.round(np.linspace(0, size - TILE, int(np.ceil(size / TILE)))).astype(int)


def pred_file(root, class_id, stem):
    return Path(root) / f"{class_id}_0" / stem / "foreground" / f"{stem}_fg_task{class_id}.png"


def process_roi(job):
    """Per-structure and per-tile rows with the run-mean score of models A and B."""
    class_id, gt_path, roots_a, roots_b, radius = job
    stem = gt_path.name.split("_mask", 1)[0]
    with Image.open(gt_path) as image:
        gt = np.asarray(image.convert("L")) > 127
    shape = gt.shape
    labels, n = ndimage.label(gt, structure=np.ones((3, 3), bool))
    if n == 0:
        return [], []
    flat = labels.ravel()
    areas = np.bincount(flat, minlength=n + 1)
    ys, xs = np.indices(shape)
    cy = np.bincount(flat, ys.ravel(), minlength=n + 1) / np.maximum(areas, 1)
    cx = np.bincount(flat, xs.ravel(), minlength=n + 1) / np.maximum(areas, 1)
    del ys, xs
    slices = ndimage.find_objects(labels)
    ids = np.array([i for i in range(1, n + 1) if areas[i] >= MIN_AREA])
    if not len(ids):
        return [], []
    keep = np.zeros(n + 1, bool)
    keep[ids] = True
    kept = labels * keep[labels]
    centroids = np.stack([cy[ids], cx[ids]], axis=1)

    masks = {}
    for key, roots in (("A", roots_a), ("B", roots_b)):
        masks[key] = [binary(p, shape) for p in (pred_file(r, class_id, stem) for r in roots)
                      if p.is_file()]
        if not masks[key]:
            return [], []

    roi = f"{class_id}_0/{stem}"
    structures = []
    hits = {k: [np.bincount(flat, m.ravel(), minlength=n + 1) for m in v] for k, v in masks.items()}
    for index, label in enumerate(ids):
        sy, sx = slices[label - 1]
        y0, y1 = max(sy.start - radius, 0), min(sy.stop + radius, shape[0])
        x0, x1 = max(sx.start - radius, 0), min(sx.stop + radius, shape[1])
        crop = kept[y0:y1, x0:x1]
        others = (crop > 0) & (crop != label)
        nn = (float(ndimage.distance_transform_edt(~others)[crop == label].min())
              if others.any() else float("inf"))
        delta = np.abs(centroids - centroids[index])
        row = dict(Class=CLASSES[class_id], ROI=roi, Area=int(areas[label]),
                   NNDistance=min(nn, radius),
                   NeighboursInWindow=int(((delta[:, 0] < TILE / 2) &
                                           (delta[:, 1] < TILE / 2)).sum()) - 1)
        for k in ("A", "B"):
            row[k] = float(np.mean([h[label] / areas[label] for h in hits[k]]))
        structures.append(row)

    patches = []
    inc_areas = areas[ids]
    for ty in tile_starts(shape[0]):
        for tx in tile_starts(shape[1]):
            inside = ((centroids[:, 0] >= ty) & (centroids[:, 0] < ty + TILE) &
                      (centroids[:, 1] >= tx) & (centroids[:, 1] < tx + TILE))
            if not inside.any():
                continue
            g = gt[ty:ty + TILE, tx:tx + TILE]
            row = dict(Class=CLASSES[class_id], ROI=roi, Structures=int(inside.sum()),
                       MedianArea=float(np.median(inc_areas[inside])))
            for k in ("A", "B"):
                f1 = []
                for m in masks[k]:
                    p = m[ty:ty + TILE, tx:tx + TILE]
                    denom = int(p.sum()) + int(g.sum())
                    f1.append(2 * int((p & g).sum()) / denom if denom else 1.0)
                row[k] = float(np.mean(f1))
            patches.append(row)
    return structures, patches


def zlog(x):
    v = np.log(np.asarray(x, float))
    return (v - v.mean()) / (v.std() or 1.0)


def clustered_ols(y, X, groups, reps, rng):
    """OLS coefficients with percentile CIs from a bootstrap over whole ROIs."""
    design = np.column_stack([np.ones(len(y)), X])
    coef = np.linalg.lstsq(design, y, rcond=None)[0]
    uniq, inverse = np.unique(groups, return_inverse=True)
    counts = rng.multinomial(len(uniq), np.full(len(uniq), 1 / len(uniq)), size=reps)
    boot = []
    for c in counts:
        w = np.sqrt(c[inverse].astype(float))
        boot.append(np.linalg.lstsq(design * w[:, None], y * w, rcond=None)[0])
    lo, hi = np.percentile(np.array(boot), [2.5, 97.5], axis=0)
    return coef[1:], lo[1:], hi[1:]


def column(rows, key, cast=float):
    return np.array([cast(r[key]) for r in rows])


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--model-a", nargs="+", required=True, help="results folders, one per run")
    parser.add_argument("--model-b", nargs="+", required=True, help="results folders, one per run")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--radius", type=int, default=256)
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    jobs = [(cid, p, args.model_a, args.model_b, args.radius)
            for cid in CROWD_CLASSES.values()
            for p in sorted((args.data_root / "test_gt" / f"{cid}_0").glob("*_mask*.png"))]
    structures, patches = [], []
    with ProcessPoolExecutor(args.workers) as pool:
        for s, p in pool.map(process_roi, jobs):
            structures += s
            patches += p
    write_csv(args.output / "structures.csv", structures)
    write_csv(args.output / "patches.csv", patches)

    rng = np.random.default_rng(args.seed)
    summary = []
    for name in CROWD_CLASSES:
        rows = [r for r in structures if r["Class"] == name]
        if rows:
            diff = 100 * (column(rows, "A") - column(rows, "B"))
            roi = column(rows, "ROI", str)
            # Distance enters with a negative sign so that positive = more crowded.
            for measure, x, sign in (("distance to nearest structure", column(rows, "NNDistance"), -1),
                                     ("structures in 512 window", column(rows, "NeighboursInWindow") + 1, 1)):
                coef, lo, hi = clustered_ols(diff, np.column_stack([zlog(column(rows, "Area")),
                                                                    sign * zlog(x)]),
                                             roi, args.bootstrap, rng)
                summary.append(dict(Level="structure (predicted fraction)", Class=name,
                                    Crowding=measure, N=len(rows), ROIs=len(set(roi)),
                                    Size=coef[0], SizeLow=lo[0], SizeHigh=hi[0],
                                    CrowdingCoef=coef[1], CrowdingLow=lo[1], CrowdingHigh=hi[1]))
        rows = [r for r in patches if r["Class"] == name]
        if rows:
            diff = 100 * (column(rows, "A") - column(rows, "B"))
            roi = column(rows, "ROI", str)
            coef, lo, hi = clustered_ols(diff, np.column_stack([zlog(column(rows, "MedianArea")),
                                                                zlog(column(rows, "Structures"))]),
                                         roi, args.bootstrap, rng)
            summary.append(dict(Level="patch (pixel F1)", Class=name,
                                Crowding="structures per patch", N=len(rows), ROIs=len(set(roi)),
                                Size=coef[0], SizeLow=lo[0], SizeHigh=hi[0],
                                CrowdingCoef=coef[1], CrowdingLow=lo[1], CrowdingHigh=hi[1]))
    write_csv(args.output / "regression_coefficients.csv", summary)
    print("Coefficients: percentage points of (A - B) per standard deviation, 95% ROI-bootstrap CI")
    for r in summary:
        print(f"{r['Class']:<4} {r['Level']:<31} size {r['Size']:+.2f} [{r['SizeLow']:+.2f}, {r['SizeHigh']:+.2f}]"
              f"  crowding ({r['Crowding']}) {r['CrowdingCoef']:+.2f} [{r['CrowdingLow']:+.2f}, {r['CrowdingHigh']:+.2f}]")


if __name__ == "__main__":
    main()
