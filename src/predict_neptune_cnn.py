"""Sliding-window inference of the CNN baselines on whole NEPTUNE test ROIs.

Models: omniseg, omniseg_lunit, conemos, resconemos, multi_head_unet. 512x512 tiles
with 50% overlap, softmax probabilities averaged over overlapping tiles. Output layout
is the same as predict_neptune_pact.py:

    <save_test_dir>/results/<class>_0/<roi>/foreground/<roi>_fg_task<k>.png   (0-255)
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
                           patch_batch, patch_coords, patchx, patchy, segmentation, segmentation_count, c,
                           probability_mode="independent_sigmoid"):
    """
    TF-style small-patch loop ported for PyTorch model:
    - imgpatch: a big patch (H,W,3)
    - inp_patch_size: (h,w) model input patch size
    - stride: stride between small patches
    - batch_size: number of small patches per inference
    - patch_batch: numpy buffer shape (batch_size, h, w, C)
    - patch_coords: list length batch_size, stores (y,x) offsets
    - c: current fill count in patch_batch
    Returns updated segmentation, segmentation_count, patch_batch, patch_coords, None, c, False
    """
    otp_patch_size = inp_patch_size 

    # Calculate loop ranges to ensure we cover all pixels
    # For y: we need to process until imgpatch.shape[0], ensuring last patch ends at the edge
    y_end = imgpatch.shape[0]
    x_end = imgpatch.shape[1]
    
    # Start positions: regular stride-based positions
    y_positions = list(range(0, y_end - inp_patch_size[0] + 1, stride))
    x_positions = list(range(0, x_end - inp_patch_size[1] + 1, stride))
    
    # Add final positions if there are remaining pixels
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
                # run model on full batch
                sys.stdout.write('x: {:^6}, y: {:^6}\r'.format(patchx + j, patchy + i))

                batch_tensor = torch.from_numpy(patch_batch).permute(0, 3, 1, 2).float().to(device)
                task_id_tensor = torch.tensor([int(task_id)] * batch_size, dtype=torch.long).to(device)
                with torch.no_grad():
                    preds = model(batch_tensor, task_id_tensor)
                    preds = (torch.softmax(preds, dim=1)
                             if probability_mode == "softmax" else torch.sigmoid(preds))
                    preds = preds.cpu().numpy()

                # accumulate preds into segmentation (preds channel dim -> last dim)
                for k, coord in enumerate(patch_coords):
                    if coord is None:
                        continue
                    y0, x0 = coord
                    pred_hw = preds[k].transpose(1, 2, 0)  # (H, W, C)
                    segmentation[y0:y0 + otp_patch_size[0], x0:x0 + otp_patch_size[1], :] += pred_hw
                    segmentation_count[y0:y0 + otp_patch_size[0], x0:x0 + otp_patch_size[1], :] += 1

                # reset batch
                c = 0
                patch_coords = [None] * batch_size

    return segmentation, segmentation_count, patch_batch, patch_coords, None, c, False


def apply_model_from_disk_pytorch(imageList, model, device, args,
                                  big_patch_size=(4096,4096),
                                  model_input_size=(512,512),
                                  batch_size=4):
    """
    PyTorch wrapper using TF-style big/small patch sliding windows and accumulation.
    Uses args (dict-like) for stride, thresholds, save paths, task list.
    """
    model.eval()
    inp_patch_size = (int(model_input_size[0]), int(model_input_size[1]))
    PATCH_SIZE = (int(big_patch_size[0]), int(big_patch_size[1]))
    stride = int(inp_patch_size[0] * 0.5)
    num_classes = int(args.get("num_classes", 2))
    save_test_dir = os.path.join(args.get("save_test_dir"), "results")
    task_list = args.get("classes", [0])
    probability_mode = args.get("probability_mode", "softmax")
    match_task_folder = args.get("match_task_folder", False)

    # Align PATCH_SIZE to stride / inp_patch_size as TF code does
    PATCH_SIZE = (int((((PATCH_SIZE[0] - inp_patch_size[0]) // stride) * stride) + inp_patch_size[0]),
                  int((((PATCH_SIZE[1] - inp_patch_size[1]) // stride) * stride) + inp_patch_size[1]))

    for file in imageList:
        base_name = os.path.splitext(os.path.basename(file))[0]
        img_np = np.array(Image.open(file).convert('RGB')).astype(np.float32)
        orig_h, orig_w = img_np.shape[:2]

        # Compute accumulator size (no global padding)
        padding_y = (inp_patch_size[0] - (orig_h % inp_patch_size[0])) % inp_patch_size[0]
        padding_x = (inp_patch_size[1] - (orig_w % inp_patch_size[1])) % inp_patch_size[1]
        acc_h = orig_h + padding_y
        acc_w = orig_w + padding_x

        subfolder = os.path.basename(os.path.dirname(file))
        output_dir = os.path.join(save_test_dir, subfolder, base_name)
        os.makedirs(output_dir, exist_ok=True)
        shutil.copy(file, os.path.join(output_dir, os.path.basename(file)))

        for task_id in task_list:
            if match_task_folder and subfolder != f"{task_id}_0":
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

            # Big-patch loops iterate over original image size
            step_y = PATCH_SIZE[0] - inp_patch_size[0] + stride
            step_x = PATCH_SIZE[1] - inp_patch_size[1] + stride
            
            for y in range(0, orig_h, step_y):
                for x in range(0, orig_w, step_x):
                    sizey = min(PATCH_SIZE[0], acc_h - y)
                    sizex = min(PATCH_SIZE[1], acc_w - x)

                    # Create local tile with only existing pixels
                    imgpatch = np.zeros((sizey, sizex, 3), dtype=img_np.dtype)
                    y_end = min(y + sizey, orig_h)
                    x_end = min(x + sizex, orig_w)
                    tile = img_np[y:y_end, x:x_end, :]
                    imgpatch[:tile.shape[0], :tile.shape[1], :] = tile

                    patchx, patchy = x, y

                    if not first_patch:
                        segmentation, segmentation_count, patch_batch, patch_coords, _, c, _ = _process_patch_pytorch(model, device, prev_imgpatch, task_id, inp_patch_size,
                                               stride, batch_size, patch_batch, patch_coords,
                                               prev_patchx, prev_patchy, segmentation, segmentation_count, c,
                                               probability_mode)

                    prev_imgpatch = imgpatch
                    prev_patchx = patchx
                    prev_patchy = patchy
                    first_patch = False

            # Process final big patch
            if not first_patch and prev_imgpatch is not None:
                segmentation, segmentation_count, patch_batch, patch_coords, _, c, _ = _process_patch_pytorch(model, device, prev_imgpatch, task_id, inp_patch_size,
                                       stride, batch_size, patch_batch, patch_coords,
                                       prev_patchx, prev_patchy, segmentation, segmentation_count, c,
                                       probability_mode)

            # Process leftover partial batch
            if c > 0:
                compact_batch = patch_batch[:c].copy()
                compact_coords = patch_coords[:c].copy()
                batch_tensor = torch.from_numpy(compact_batch).permute(0, 3, 1, 2).float().to(device)
                task_id_tensor = torch.tensor([task_id] * len(compact_batch), dtype=torch.long).to(device)
                with torch.no_grad():
                    preds = model(batch_tensor, task_id_tensor)
                    preds = (torch.softmax(preds, dim=1)
                             if probability_mode == "softmax" else torch.sigmoid(preds))
                    preds = preds.cpu().numpy()
                for k, coord in enumerate(compact_coords):
                    if coord is None:
                        continue
                    y0, x0 = coord
                    pred_hw = preds[k].transpose(1, 2, 0)
                    segmentation[y0:y0 + inp_patch_size[0], x0:x0 + inp_patch_size[1], :] += pred_hw
                    segmentation_count[y0:y0 + inp_patch_size[0], x0:x0 + inp_patch_size[1], :] += 1

            # Process output exactly like TF version
            seg_file = np.zeros(shape=(orig_h, orig_w), dtype=np.uint8)
            # print(f"Segmentation range: {segmentation.min():.3f} to {segmentation.max():.3f}")
            # print(f"Count range: {segmentation_count.min():.0f} to {segmentation_count.max():.0f}")

            for y in range(0, orig_h, PATCH_SIZE[1]):
                for x in range(0, orig_w, PATCH_SIZE[0]):
                    y2 = min(y + PATCH_SIZE[1], orig_h)
                    x2 = min(x + PATCH_SIZE[0], orig_w)
                    patch = (np.divide(segmentation[y:y2, x:x2, 1],
                                     (segmentation_count[y:y2, x:x2, 1] + 1e-8)) * 255).astype(np.uint8)
                    
                    # THRESHOLD = 127  # Adjust this value (0-255)
                    # patch = np.where(patch >= THRESHOLD, 255, 0).astype(np.uint8)
                    # print(f"Patch range: {patch.min()} to {patch.max()}")
                    patch[segmentation_count[y:y2, x:x2, 1] == 0] = 0
                    seg_file[y:y2, x:x2] = patch

            # Save in the same directory structure as before
            fg_dir = os.path.join(output_dir, "foreground")
            os.makedirs(fg_dir, exist_ok=True)
            Image.fromarray(seg_file).save(os.path.join(fg_dir, f"{base_name}_fg_task{task_id}.png"))
            print(f"Saved task {task_id} mask for {base_name}")

    return os.path.join(save_test_dir)



# ================= run_inference =================
def run_inference(args):
    """
    Main inference runner that:
    1. Sets up device and model
    2. Loads checkpoint if specified
    3. Creates dataset and gets image list
    4. Calls apply_model_from_disk_pytorch with proper args
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    cudnn.benchmark = True

    arch = args.model_architecture
    if arch == "omniseg":
        from omniseg import UNet2D
        model = UNet2D(num_classes=args.num_classes)
    elif arch == "omniseg_lunit":
        from omniseg_lunit import UNet2D
        model = UNet2D(num_classes=args.num_classes, checkpoint_path=None)  # weights come from the checkpoint
    elif arch == "conemos":
        from conemos import UNet2D
        model = UNet2D()
    elif arch == "resconemos":
        from res_conemos import ResConemos
        model = ResConemos()
    elif arch == "multi_head_unet":
        # model(x, task_ids) returns the head of the queried class
        from multi_head_unet import UNet2D
        model = UNet2D(num_classes=args.num_classes, weight_std=False)
    else:
        raise ValueError(f"Unknown architecture: {arch}")
    model.to(device)

    # Load checkpoint if specified
    if not args.reload_path or not os.path.isfile(args.reload_path):
        raise FileNotFoundError(f"Checkpoint not found: {args.reload_path}")
    checkpoint = torch.load(args.reload_path, map_location=device)
    model.load_state_dict(checkpoint['model'] if isinstance(checkpoint, dict) and
                          'model' in checkpoint else checkpoint)
    model.eval()

    # Create dataset and get image list
    dataset = TestOmniSegDataset(args.valset_dir)
    imageList = [sample[0] for sample in dataset.samples]
    if args.match_task_folder:
        folders = {f"{task_id}_0" for task_id in args.classes}
        imageList = [path for path in imageList
                     if os.path.basename(os.path.dirname(path)) in folders]
    if args.image_id:
        imageList = [path for path in imageList
                     if os.path.splitext(os.path.basename(path))[0] == args.image_id]

    args_dict = vars(args)


    # Run inference
    return apply_model_from_disk_pytorch(
        imageList=imageList,
        model=model,
        device=device,
        args=args_dict,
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

    parser = argparse.ArgumentParser(description="CNN-baseline inference on NEPTUNE test ROIs")
    parser.add_argument("--config", type=str, default=args_config.config)
    parser.add_argument("--valset_dir", type=str, default=cfg_dict.get("testset_dir"))
    parser.add_argument("--save_test_dir", type=str, default=cfg_dict.get("save_test_dir"))
    parser.add_argument("--reload_path", type=str, default=cfg_dict.get("test_reload_path"))
    parser.add_argument("--big_patch_size", type=str, default=cfg_dict.get("test_big_patch_size", "3000,3000"))
    parser.add_argument("--input_size", type=str, default=cfg_dict.get("input_size", "512,512"))
    parser.add_argument("--batch_size", type=int, default=int(cfg_dict.get("test_batch_size", 4)))
    parser.add_argument("--classes", type=str2val, default=cfg_dict.get("classes"))
    parser.add_argument("--FP16", type=str2bool, default=False)
    parser.add_argument("--num_classes", type=int, default=int(cfg_dict.get("num_classes", 2)))
    parser.add_argument("--model-architecture", default=cfg_dict.get("architecture"),
                        choices=("omniseg", "omniseg_lunit", "conemos", "resconemos", "multi_head_unet"))
    parser.add_argument("--probability-mode", choices=("independent_sigmoid", "softmax"),
                        default="softmax", help="softmax over the two logits (default)")
    parser.add_argument("--match-task-folder", action="store_true")
    parser.add_argument("--image-id", help="Limit inference to one image stem for a smoke check")
    parser.add_argument("--gpu", type=str, default=cfg_dict.get("gpu", "None"))
    return parser

if __name__ == "__main__":
    parser = get_arguments()
    args = parser.parse_args()
    if not args.model_architecture:
        parser.error("set architecture in the config or pass --model-architecture")
    if args.gpu and args.gpu.lower() != "none" and "CUDA_VISIBLE_DEVICES" not in os.environ:
        os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    run_inference(args)
