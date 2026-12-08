"""Whole-slide inference on CMIL test slides (.svs).

Predictions are saved on the grid of SVS level ``--level`` (default 1). With
``--input-scale 2`` (default) the model sees tiles that are two
times finer than that level: on CMIL, level 1 is a 4x downsample of the 40x scan
(10x), so the model input is 20x, the magnification of the training patches. Each
512x512 model tile is read from level 0, box-averaged to 512 px, and its
probabilities are box-averaged back to the output level. Tiles overlap by 50% and
probabilities of overlapping tiles are averaged.

All five classes are queried. For every slide the script writes

    <output>/<slide>/<class>_prob.png   foreground probability (0-255)
    <output>/<slide>/<class>_pred.png   probability > --threshold (0/255)
    <output>/<slide>/metadata.json

which evaluation/evaluate_cmil.py turns into one label per pixel and scores.

Examples
    # PACT (model options come from the training config)
    python src/predict_cmil.py --model pact --config configs/cmil/pact_conch.cfg \\
        --checkpoint runs/cmil/pact_conch/run1/best_val_f1.pth \\
        --wsi-dir data/CMIL/wsi --slides SLIDE_A SLIDE_B --output predictions/cmil/pact_conch/run1
    # CNN baseline
    python src/predict_cmil.py --model omniseg --checkpoint ... --wsi-dir ... --slides ... --output ...
"""
import argparse
import configparser
import json
import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))

# Class k of the CMIL patch folders <k>_0 (same order as in training).
CLASSES = ('tubules', 'glomeruli', 'cortical_interstitium',
           'medullary_interstitium', 'vessels')
CNN_MODELS = ('omniseg', 'omniseg_lunit', 'conemos', 'resconemos', 'multi_head_unet')


def read_config(path):
    from utils.helper import str2val
    config = configparser.ConfigParser()
    if not config.read(path):
        raise FileNotFoundError(path)
    return {key: str2val(val) for section in config.sections()
            for key, val in config[section].items()}


def load_model(args, device):
    import torch
    if args.model == 'pact':
        from pact import add_pact_arguments, build_pact_from_args, normalisation
        parser = argparse.ArgumentParser()
        add_pact_arguments(parser, read_config(args.config))
        model_args = parser.parse_args([])
        if args.encoder_checkpoint:
            model_args.encoder_checkpoint = args.encoder_checkpoint
        if model_args.naive_multiclass:
            raise NotImplementedError('naive_multiclass is evaluated on NEPTUNE only')
        model = build_pact_from_args(model_args)
        norm = normalisation(model_args.encoder_type, model_args.encoder_weights)
    elif args.model == 'omniseg':
        from omniseg import UNet2D
        model, norm = UNet2D(num_classes=2), None
    elif args.model == 'omniseg_lunit':
        from omniseg_lunit import UNet2D
        model, norm = UNet2D(num_classes=2, checkpoint_path=None), None
    elif args.model == 'conemos':
        from conemos import UNet2D
        model, norm = UNet2D(), None
    elif args.model == 'resconemos':
        from res_conemos import UNet2D
        model, norm = UNet2D(), None
    elif args.model == 'multi_head_unet':
        from multi_head_unet import UNet2D
        model, norm = UNet2D(num_classes=2, weight_std=False), None
    else:
        raise ValueError(f'Unsupported model: {args.model}')
    saved = torch.load(args.checkpoint, map_location='cpu')
    model.load_state_dict(saved['model'] if isinstance(saved, dict) and 'model' in saved else saved)
    return model.to(device).eval(), norm


def predict(model, name, norm, rgb, tasks, device):
    """Foreground probability of each queried class for one 512x512 RGB tile."""
    import torch
    x = torch.from_numpy(np.asarray(rgb, dtype=np.float32) / 255).permute(2, 0, 1).unsqueeze(0).to(device)
    if norm is not None:
        mean = x.new_tensor(norm[0])[None, :, None, None]
        std = x.new_tensor(norm[1])[None, :, None, None]
        x = (x - mean) / std
    with torch.inference_mode():
        if name == 'multi_head_unet':
            logits_by_task = model(x, task_id=None)
            return {task: torch.softmax(logits_by_task[task], dim=1)[0, 1].cpu().numpy()
                    for task in tasks}
        if name == 'pact':
            # The class enters only after the image encoder (FiLM in the decoder), so the
            # tile is encoded once and all classes are decoded as one batch.
            activations = model.extractor.forward_image(x)
            cached = [a.expand(len(tasks), *a.shape[1:]) for a in activations]
            model.extractor.forward_image = lambda pixel_values: list(cached)
            try:
                ids = torch.tensor(list(tasks), dtype=torch.long, device=device)
                logits = model(pixel_values=x.expand(len(tasks), -1, -1, -1), task_ids=ids,
                               device=device)
            finally:
                del model.extractor.forward_image  # restore the class method
            probs = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()
            return {task: probs[i] for i, task in enumerate(tasks)}
        out = {}
        for task in tasks:
            ids = torch.tensor([task], dtype=torch.long, device=device)
            out[task] = torch.softmax(model(x, ids), dim=1)[0, 1].cpu().numpy()
        return out


def positions(start, length, limit, patch=512, stride=256):
    stop = min(start + length, limit)
    first = max(0, (start // stride - 1) * stride)
    return [p for p in range(first, stop, stride) if p + patch > start]


def run_slide(args, slide_id, model, norm, device):
    import openslide
    slide_path = Path(args.wsi_dir) / f'{slide_id}.svs'
    if not slide_path.is_file():
        raise FileNotFoundError(slide_path)
    output = Path(args.output) / slide_id
    output.mkdir(parents=True, exist_ok=True)
    tasks = list(range(len(CLASSES)))
    with openslide.OpenSlide(str(slide_path)) as slide:
        if args.level >= slide.level_count:
            raise ValueError(f'{slide_id}: level {args.level} unavailable')
        width, height = slide.level_dimensions[args.level]
        downsample = slide.level_downsamples[args.level]
        level0 = list(slide.dimensions)
        sums = {task: np.zeros((height, width), dtype=np.float32) for task in tasks}
        counts = np.zeros((height, width), dtype=np.uint8)
        scale = args.input_scale
        tile = 512 // scale  # model tile footprint in output-level pixels
        read_size = round(512 * downsample / scale)  # level-0 pixels per model tile side
        tile_count = 0
        for y in positions(0, height, height, patch=tile, stride=tile // 2):
            for x in positions(0, width, width, patch=tile, stride=tile // 2):
                location = (round(x * downsample), round(y * downsample))
                if scale == 1:
                    image = slide.read_region(location, args.level, (512, 512)).convert('RGB')
                else:
                    image = slide.read_region(location, 0, (read_size, read_size)).convert('RGB')
                    image = image.reduce(read_size // 512) if read_size % 512 == 0 else \
                        image.resize((512, 512), Image.BOX)
                probabilities = predict(model, args.model, norm, image, tasks, device)
                if scale > 1:
                    probabilities = {task: p.reshape(tile, scale, tile, scale).mean(axis=(1, 3))
                                     for task, p in probabilities.items()}
                bx, by = min(x + tile, width), min(y + tile, height)
                target = np.s_[y:by, x:bx]
                source = np.s_[0:by - y, 0:bx - x]
                counts[target] += 1
                for task in tasks:
                    sums[task][target] += probabilities[task][source]
                tile_count += 1
                if tile_count % 200 == 0:
                    print(f'{slide_id}: {tile_count} tiles', flush=True)
    if np.any(counts == 0):
        raise RuntimeError('Uncovered output pixels')
    for task in tasks:
        probability = sums.pop(task) / counts
        Image.fromarray(np.uint8(probability * 255)).save(output / f'{CLASSES[task]}_prob.png')
        Image.fromarray(np.uint8(probability > args.threshold) * 255).save(
            output / f'{CLASSES[task]}_pred.png')
    (output / 'metadata.json').write_text(json.dumps({
        'slide': slide_id, 'model': args.model, 'checkpoint': str(args.checkpoint),
        'level': args.level, 'level_dimensions': [width, height],
        'level_downsample': downsample, 'level0_dimensions': level0, 'tiles': tile_count, 'threshold': args.threshold,
        'classes': list(CLASSES), 'input_scale': args.input_scale}, indent=2) + '\n')
    print(f'Saved {output}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--model', required=True, choices=('pact',) + CNN_MODELS)
    parser.add_argument('--config', help='PACT training config (model options); --model pact only')
    parser.add_argument('--encoder-checkpoint', help='Override the UNI weights path of the config')
    parser.add_argument('--checkpoint', required=True, help='Trained model (best_val_f1.pth)')
    parser.add_argument('--wsi-dir', required=True, help='Folder with <slide>.svs')
    parser.add_argument('--slides', nargs='+', required=True, help='Slide ids (file stems)')
    parser.add_argument('--output', required=True)
    parser.add_argument('--level', type=int, default=1)
    parser.add_argument('--input-scale', type=int, default=2, choices=(1, 2, 4))
    parser.add_argument('--threshold', type=float, default=0.5)
    parser.add_argument('--gpu', default=None)
    args = parser.parse_args()
    if args.model == 'pact' and not args.config:
        parser.error('--model pact needs --config')
    if args.gpu is not None:
        os.environ.setdefault('CUDA_VISIBLE_DEVICES', args.gpu)
    import torch
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model, norm = load_model(args, device)
    for slide_id in args.slides:
        run_slide(args, slide_id, model, norm, device)


if __name__ == '__main__':
    main()
