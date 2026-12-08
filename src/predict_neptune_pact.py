"""Sliding-window PACT inference on whole NEPTUNE test ROIs.

512x512 tiles with 50% overlap; the softmax probabilities of overlapping tiles are
averaged. For every ROI in <testset_dir>/<class>_0/ the probability map of each queried
class is written to

    <save_test_dir>/results/<class>_0/<roi>/foreground/<roi>_fg_task<k>.png   (0-255)

With --match-task-folder only the annotated class of each ROI folder is predicted
(all that the NEPTUNE evaluation needs).
"""
import argparse
import os
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset
import torch.backends.cudnn as cudnn
import configparser
import ast
import sys
import shutil
import warnings
import torchvision.transforms as T

warnings.filterwarnings('ignore')
os.environ["TOKENIZERS_PARALLELISM"] = "false"

from pact import build_pact_from_args, add_pact_arguments, normalisation

# ================= Preprocessing =================
clip_normalize = T.Normalize(
    mean=[0.48145466, 0.4578275, 0.40821073], 
    std=[0.26862954, 0.26130258, 0.27577711]
)

# ================= Helpers =================
def str2bool(v):
    if v.lower() in ('yes', 'true', 't', 'y', '1'):
        return True
    elif v.lower() in ('no', 'false', 'f', 'n', '0'):
        return False
    else:
        raise argparse.ArgumentTypeError('Boolean value expected.')

def str2val(v):
    try:
        return ast.literal_eval(v)
    except Exception:
        return v

# ================= Dataset =================
class TestOmniSegDataset(Dataset):
    def __init__(self, root_dir):
        self.samples = []
        for subfolder in os.listdir(root_dir):
            folder_path = os.path.join(root_dir, subfolder)
            if not os.path.isdir(folder_path):
                continue
            for fname in os.listdir(folder_path):
                if fname.lower().endswith(('.png', '.jpg', '.jpeg', '.tif')):
                    self.samples.append((os.path.join(folder_path, fname), fname, subfolder))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, fname, subfolder = self.samples[idx]
        img = Image.open(img_path).convert('RGB')
        img = np.array(img).astype(np.float32) / 255.0
        return img, fname, subfolder

# ================= Patch processing =================
def _process_patch_pytorch(model, device, imgpatch, task_id, inp_patch_size, stride, batch_size,
                           patch_batch, patch_coords, patchx, patchy, segmentation, segmentation_count, c):
    
    otp_patch_size = inp_patch_size 
    y_end = imgpatch.shape[0]
    x_end = imgpatch.shape[1]
    
    y_positions = list(range(0, y_end - inp_patch_size[0] + 1, stride))
    x_positions = list(range(0, x_end - inp_patch_size[1] + 1, stride))
    
    if y_positions[-1] + inp_patch_size[0] < y_end:
        y_positions.append(y_end - inp_patch_size[0])
    if x_positions[-1] + inp_patch_size[1] < x_end:
        x_positions.append(x_end - inp_patch_size[1])

    for i in y_positions:
        for j in x_positions:
            patch = imgpatch[i:i + inp_patch_size[0], j:j + inp_patch_size[1], :].astype(np.float32)
            patch = patch / 255.0

            patch_batch[c, :, :, :] = patch
            patch_coords[c] = (patchy + i, patchx + j)
            c += 1

            if c == batch_size:
                sys.stdout.write('x: {:^6}, y: {:^6}\r'.format(patchx + j, patchy + i))

                batch_tensor = torch.from_numpy(patch_batch).permute(0, 3, 1, 2).float().to(device)
                
                batch_tensor_normed = clip_normalize(batch_tensor)
                task_ids_tensor = torch.full((batch_size,), task_id, dtype=torch.long, device=device)

                with torch.no_grad():
                    preds = model(pixel_values=batch_tensor_normed, task_ids=task_ids_tensor, device=device)
                    # Convert to Probabilities and reshape from [B, C, H, W] to [B, H, W, C]
                    probs = torch.softmax(preds, dim=1)
                    probs = probs.permute(0, 2, 3, 1).cpu().numpy()

                for k, coord in enumerate(patch_coords):
                    if coord is None:
                        continue
                    y0, x0 = coord
                    pred_hw = probs[k]  # Shape is now (H, W, 2)
                    segmentation[y0:y0 + otp_patch_size[0], x0:x0 + otp_patch_size[1], :] += pred_hw
                    segmentation_count[y0:y0 + otp_patch_size[0], x0:x0 + otp_patch_size[1], :] += 1

                c = 0
                patch_coords = [None] * batch_size

    return segmentation, segmentation_count, patch_batch, patch_coords, None, c, False


def apply_model_from_disk_pytorch(imageList, model, device, args,
                                  big_patch_size=(4096,4096),
                                  model_input_size=(512,512),
                                  batch_size=4):
    
    model.eval()
    inp_patch_size = (int(model_input_size[0]), int(model_input_size[1]))
    PATCH_SIZE = (int(big_patch_size[0]), int(big_patch_size[1]))
    stride = int(inp_patch_size[0] * 0.5)
    num_classes = int(args.get("num_classes", 2))
    save_test_dir = os.path.join(args.get("save_test_dir"), "results")
    task_list = args.get("classes", [0])
    # Naive baseline (no one-hot/FiLM): one pass per image, num_classes = M+1 softmax channels
    # (0 = background, t+1 = class t); each class mask is the argmax, saved as 0/255.
    naive = bool(args.get("naive_multiclass", False))
    passes = [task_list[0]] if naive else task_list

    PATCH_SIZE = (int((((PATCH_SIZE[0] - inp_patch_size[0]) // stride) * stride) + inp_patch_size[0]),
                  int((((PATCH_SIZE[1] - inp_patch_size[1]) // stride) * stride) + inp_patch_size[1]))

    for file in imageList:
        base_name = os.path.splitext(os.path.basename(file))[0]
        img_np = np.array(Image.open(file).convert('RGB')).astype(np.float32)
        orig_h, orig_w = img_np.shape[:2]

        padding_y = (inp_patch_size[0] - (orig_h % inp_patch_size[0])) % inp_patch_size[0]
        padding_x = (inp_patch_size[1] - (orig_w % inp_patch_size[1])) % inp_patch_size[1]
        acc_h = orig_h + padding_y
        acc_w = orig_w + padding_x

        subfolder = os.path.basename(os.path.dirname(file))
        output_dir = os.path.join(save_test_dir, subfolder, base_name)
        os.makedirs(output_dir, exist_ok=True)
        shutil.copy(file, os.path.join(output_dir, os.path.basename(file)))

        for task_id in passes:
            if args.get("match_task_folder") and not naive and subfolder != f"{task_id}_0":
                continue
            segmentation = np.zeros((acc_h, acc_w, num_classes), dtype=np.float32)
            segmentation_count = np.zeros((acc_h, acc_w, num_classes), dtype=np.float32)

            channels = 3
            patch_batch = np.zeros((batch_size, inp_patch_size[0], inp_patch_size[1], channels), dtype=np.float32)
            patch_coords = [None] * batch_size
            c = 0
            first_patch = True
            prev_imgpatch = None
            prev_patchx = None
            prev_patchy = None

            step_y = PATCH_SIZE[0] - inp_patch_size[0] + stride
            step_x = PATCH_SIZE[1] - inp_patch_size[1] + stride
            
            for y in range(0, orig_h, step_y):
                for x in range(0, orig_w, step_x):
                    sizey = min(PATCH_SIZE[0], acc_h - y)
                    sizex = min(PATCH_SIZE[1], acc_w - x)

                    imgpatch = np.zeros((sizey, sizex, 3), dtype=img_np.dtype)
                    y_end = min(y + sizey, orig_h)
                    x_end = min(x + sizex, orig_w)
                    tile = img_np[y:y_end, x:x_end, :]
                    imgpatch[:tile.shape[0], :tile.shape[1], :] = tile

                    patchx, patchy = x, y

                    if not first_patch:
                        segmentation, segmentation_count, patch_batch, patch_coords, _, c, _ = _process_patch_pytorch(model, device, prev_imgpatch, task_id, inp_patch_size,
                                                                                       stride, batch_size, patch_batch, patch_coords,
                                                                                       prev_patchx, prev_patchy, segmentation, segmentation_count, c)

                    prev_imgpatch = imgpatch
                    prev_patchx = patchx
                    prev_patchy = patchy
                    first_patch = False

            if not first_patch and prev_imgpatch is not None:
                segmentation, segmentation_count, patch_batch, patch_coords, _, c, _ = _process_patch_pytorch(model, device, prev_imgpatch, task_id, inp_patch_size,
                                                                               stride, batch_size, patch_batch, patch_coords,
                                                                               prev_patchx, prev_patchy, segmentation, segmentation_count, c)

            if c > 0:
                compact_batch = patch_batch[:c].copy()
                compact_coords = patch_coords[:c].copy()
                batch_tensor = torch.from_numpy(compact_batch).permute(0, 3, 1, 2).float().to(device)
                
                batch_tensor_normed = clip_normalize(batch_tensor)
                task_ids_tensor = torch.full((c,), task_id, dtype=torch.long, device=device)
                
                with torch.no_grad():
                    preds = model(pixel_values=batch_tensor_normed, task_ids=task_ids_tensor, device=device)
                    probs = torch.softmax(preds, dim=1)
                    probs = probs.permute(0, 2, 3, 1).cpu().numpy()

                for k, coord in enumerate(compact_coords):
                    if coord is None:
                        continue
                    y0, x0 = coord
                    pred_hw = probs[k]
                    segmentation[y0:y0 + inp_patch_size[0], x0:x0 + inp_patch_size[1], :] += pred_hw
                    segmentation_count[y0:y0 + inp_patch_size[0], x0:x0 + inp_patch_size[1], :] += 1

            fg_dir = os.path.join(output_dir, "foreground")
            os.makedirs(fg_dir, exist_ok=True)
            if naive:
                counts = segmentation_count[:orig_h, :orig_w, 0]
                label_map = segmentation[:orig_h, :orig_w, :].argmax(axis=2)
                for out_task in task_list:
                    seg_file = ((label_map == int(out_task) + 1) & (counts > 0)).astype(np.uint8) * 255
                    Image.fromarray(seg_file).save(os.path.join(fg_dir, f"{base_name}_fg_task{out_task}.png"))
                print(f"Saved naive argmax masks for tasks {list(task_list)} of {base_name}")
                continue

            seg_file = np.zeros(shape=(orig_h, orig_w), dtype=np.uint8)

            for y in range(0, orig_h, PATCH_SIZE[1]):
                for x in range(0, orig_w, PATCH_SIZE[0]):
                    y2 = min(y + PATCH_SIZE[1], orig_h)
                    x2 = min(x + PATCH_SIZE[0], orig_w)
                    
                    # Channel 1 is the foreground probability map we want
                    patch = (np.divide(segmentation[y:y2, x:x2, 1],
                                     (segmentation_count[y:y2, x:x2, 1] + 1e-8)) * 255).astype(np.uint8)
                    
                    patch[segmentation_count[y:y2, x:x2, 1] == 0] = 0
                    seg_file[y:y2, x:x2] = patch

            Image.fromarray(seg_file).save(os.path.join(fg_dir, f"{base_name}_fg_task{task_id}.png"))
            print(f"Saved task {task_id} mask for {base_name}")

    return os.path.join(save_test_dir)

# ================= run_inference =================
def run_inference(args):
    global clip_normalize
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    cudnn.benchmark = True
    mean, std = normalisation(args.encoder_type, args.encoder_weights)
    clip_normalize = T.Normalize(mean=mean, std=std)

    model = build_pact_from_args(args).to(device)
    if not args.reload_path or not os.path.isfile(args.reload_path):
        raise FileNotFoundError(f"Checkpoint not found: {args.reload_path}")
    print(f"Loading weights from {args.reload_path}")
    checkpoint = torch.load(args.reload_path, map_location=device)
    model.load_state_dict(checkpoint['model'] if 'model' in checkpoint else checkpoint)
    model.eval()

    dataset = TestOmniSegDataset(args.valset_dir)
    imageList = sorted(sample[0] for sample in dataset.samples)
    if args.image_id:
        imageList = [p for p in imageList if os.path.splitext(os.path.basename(p))[0] == args.image_id]

    return apply_model_from_disk_pytorch(
        imageList=imageList,
        model=model,
        device=device,
        args=vars(args),
        big_patch_size=tuple(map(int, args.big_patch_size.split(','))),
        model_input_size=tuple(map(int, args.input_size.split(','))),
        batch_size=args.batch_size
    )


# ================= CLI =================
def get_arguments():
    base_parser = argparse.ArgumentParser(add_help=False)
    base_parser.add_argument("--config", type=str, required=True, help="Path to config file")
    args_config, _ = base_parser.parse_known_args()

    config = configparser.ConfigParser()
    config.read(args_config.config)
    cfg_dict = {}
    for section in config.sections():
        for key, val in config[section].items():
            cfg_dict[key] = str2val(val)

    parser = argparse.ArgumentParser(description="PACT inference on NEPTUNE test ROIs")
    parser.add_argument("--config", type=str, default=args_config.config)
    parser.add_argument("--valset_dir", type=str, default=cfg_dict.get("testset_dir"))
    parser.add_argument("--save_test_dir", type=str, default=cfg_dict.get("save_test_dir"))
    parser.add_argument("--reload_path", type=str, default=cfg_dict.get("test_reload_path"))
    parser.add_argument("--big_patch_size", type=str, default=cfg_dict.get("test_big_patch_size", "3000,3000"))
    parser.add_argument("--input_size", type=str, default=cfg_dict.get("input_size", "512,512"))
    parser.add_argument("--batch_size", type=int, default=int(cfg_dict.get("test_batch_size", 4)))
    parser.add_argument("--classes", type=str2val, default=cfg_dict.get("classes"))
    parser.add_argument("--match-task-folder", action="store_true",
                        help="Predict only the class named by each ROI's folder (<k>_0)")
    parser.add_argument("--image-id", help="Only this ROI (file stem), e.g. for a smoke test")
    parser.add_argument("--gpu", type=str, default=cfg_dict.get("gpu", "None"))
    add_pact_arguments(parser, cfg_dict)
    return parser

if __name__ == "__main__":
    parser = get_arguments()
    args = parser.parse_args()
    if args.gpu and args.gpu.lower() != "none" and "CUDA_VISIBLE_DEVICES" not in os.environ:
        os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    run_inference(args)
