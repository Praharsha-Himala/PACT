"""Score saved CMIL whole-slide predictions in the three evaluation settings.

The class-conditioned models predict each class separately, so the five saved
per-class outputs of a slide (src/predict_cmil.py) are first merged into one label
per pixel:

    label = background            if no class probability exceeds 0.5
            argmax_c p_c          otherwise

The label map is scored per class against the complete CMIL annotations in:

  whole_slide       every pixel of the slide (prediction grid, SVS level 1)
  tissue_footprint  tissue mask (closed, hole-filled, dilated) united with all GT masks
  annotated         union of the five GT masks (false positives on other classes count)

Precision, recall and F1 are computed per slide, averaged per class over the slides,
and macro-averaged over the five classes.

Expected layout
  <gt-dir>/<class>/<slide>.png      binary GT mask per class (any resolution, usually
                                    level 0), class names as in src/predict_cmil.py
  <tissue-dir>/<slide>.png          binary tissue mask (any resolution)
  <pred-root>/<slide>/{<class>_prob.png, <class>_pred.png, metadata.json}

  python evaluation/evaluate_cmil.py --pred-root predictions/cmil/pact_conch/run1 \
      --gt-dir data/CMIL/test_masks --tissue-dir data/CMIL/test_tissue \
      --output eval/cmil/pact_conch/run1
"""
import argparse
import csv
import json
import statistics
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cmil_io import png_header, sample_binary_png  # noqa: E402

Image.MAX_IMAGE_PIXELS = None  # whole-slide masks: large, trusted local files

CLASSES = ('tubules', 'glomeruli', 'cortical_interstitium',
           'medullary_interstitium', 'vessels')
SETTINGS = ('whole_slide', 'tissue_footprint', 'annotated')
FOOTPRINT_SCALE = 16   # prediction-grid pixels per pixel of the coarse tissue footprint
BOUNDARY_MARGIN = 8    # coarse-pixel dilation; keeps annotations at ragged tissue edges
STRIP = 512            # rows per block when combining the five classes


def mask_coordinates(meta, mask_path):
    """Pixel of the mask under every prediction-grid pixel (nearest neighbour)."""
    width, height = meta['level_dimensions']
    level0_w, level0_h = meta['level0_dimensions']
    mask_w, mask_h = png_header(mask_path)[:2]
    xs0 = np.rint(np.arange(width) * meta['level_downsample'])
    ys0 = np.rint(np.arange(height) * meta['level_downsample'])
    xs = np.minimum(np.rint(np.minimum(xs0, level0_w - 1) * mask_w / level0_w).astype(np.int64), mask_w - 1)
    ys = np.minimum(np.rint(np.minimum(ys0, level0_h - 1) * mask_h / level0_h).astype(np.int64), mask_h - 1)
    return xs, ys


def tissue_footprint(path, xs, ys):
    """Close narrow gaps, fill internal holes (lumens, glomeruli) and dilate the tissue."""
    coarse = sample_binary_png(path, xs[::FOOTPRINT_SCALE], ys[::FOOTPRINT_SCALE])
    coarse = ndimage.binary_closing(coarse, iterations=3)
    coarse = ndimage.binary_fill_holes(coarse)
    coarse = ndimage.binary_dilation(coarse, iterations=BOUNDARY_MARGIN)
    rows = np.arange(len(ys)) // FOOTPRINT_SCALE
    cols = np.arange(len(xs)) // FOOTPRINT_SCALE
    return coarse[rows[:, None], cols[None, :]]


def read_l_png(path, size):
    with Image.open(path) as image:
        if image.mode != 'L' or image.size != tuple(size):
            raise ValueError(f'Unexpected prediction format: {path}')
        return np.array(image, dtype=np.uint8, copy=True)


def evaluate_slide(job):
    slide, pred_dir, gt_dir, tissue_dir = job
    meta = json.loads((pred_dir / 'metadata.json').read_text())
    size = tuple(meta['level_dimensions'])
    gt_paths = [gt_dir / name / f'{slide}.png' for name in CLASSES]
    gts = np.stack([sample_binary_png(p, *mask_coordinates(meta, p)) for p in gt_paths])
    annotated = gts.any(axis=0)
    tissue_path = tissue_dir / f'{slide}.png'
    tissue = tissue_footprint(tissue_path, *mask_coordinates(meta, tissue_path)) | annotated
    regions = {'whole_slide': None, 'tissue_footprint': tissue, 'annotated': annotated}
    gt_pos = {s: [int(np.count_nonzero(g if r is None else g & r)) for g in gts]
              for s, r in regions.items()}

    preds = np.stack([read_l_png(pred_dir / f'{name}_pred.png', size) > 127 for name in CLASSES])
    probs = np.stack([read_l_png(pred_dir / f'{name}_prob.png', size) for name in CLASSES])
    tp = {s: np.zeros(5, np.int64) for s in SETTINGS}
    pp = {s: np.zeros(5, np.int64) for s in SETTINGS}
    for y in range(0, size[1], STRIP):
        rows = slice(y, min(y + STRIP, size[1]))
        # Background if no class is positive, otherwise the most probable positive class.
        score = np.where(preds[:, rows], probs[:, rows].astype(np.int16), np.int16(-1))
        winner = score.argmax(axis=0)
        labelled = score.max(axis=0) >= 0
        final = np.stack([labelled & (winner == c) for c in range(5)])
        for s, region in regions.items():
            f = final if region is None else final & region[rows][None]
            pp[s] += f.reshape(5, -1).sum(axis=1)
            tp[s] += (f & gts[:, rows]).reshape(5, -1).sum(axis=1)

    result = {}
    for s in SETTINGS:
        result[s] = []
        for c, name in enumerate(CLASSES):
            t, p, g = int(tp[s][c]), int(pp[s][c]), gt_pos[s][c]
            fp, fn = p - t, g - t
            result[s].append(dict(
                Slide=slide, Class=name,
                Precision=t / p if p else 0.0, Recall=t / g if g else 0.0,
                F1=2 * t / (2 * t + fp + fn) if 2 * t + fp + fn else 0.0,
                TP=t, FP=fp, FN=fn))
    print(f'{slide} done', flush=True)
    return result


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--pred-root', type=Path, required=True)
    parser.add_argument('--gt-dir', type=Path, required=True)
    parser.add_argument('--tissue-dir', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--slides', nargs='+', help='Default: every slide folder in --pred-root')
    parser.add_argument('--workers', type=int, default=2,
                        help='Slides in parallel (each needs several GB of memory)')
    args = parser.parse_args()
    slides = args.slides or sorted(p.parent.name for p in args.pred_root.glob('*/metadata.json'))
    if not slides:
        raise SystemExit(f'No predictions in {args.pred_root}')
    jobs = [(s, args.pred_root / s, args.gt_dir, args.tissue_dir) for s in slides]
    with Pool(args.workers) as pool:
        results = pool.map(evaluate_slide, jobs)

    for s in SETTINGS:
        per_slide = [row for result in results for row in result[s]]
        write_csv(args.output / s / 'per_slide.csv', per_slide)
        summary = [dict(Class=name, Slides=len(slides), **{
            m: statistics.mean(r[m] for r in per_slide if r['Class'] == name)
            for m in ('F1', 'Precision', 'Recall')}) for name in CLASSES]
        summary.append(dict(Class='MACRO_AVERAGE', Slides=len(slides), **{
            m: statistics.mean(r[m] for r in summary) for m in ('F1', 'Precision', 'Recall')}))
        write_csv(args.output / s / 'summary.csv', summary)
        print(f'\n{s}')
        for row in summary:
            print(f"  {row['Class']:<24} F1={row['F1']:.3f}  P={row['Precision']:.3f}  "
                  f"R={row['Recall']:.3f}")


if __name__ == '__main__':
    main()
