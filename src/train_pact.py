import argparse
import configparser
import ast
import os, sys
import pandas as pd
import random
import glob
import torch
import torch.nn as nn
from torch.utils import data
import numpy as np
import pickle
import cv2
import torch.optim as optim
import scipy.misc
import torch.backends.cudnn as cudnn
import torch.nn.functional as F
import matplotlib.pyplot as plt
import warnings
import math
import torchvision.transforms as T
from pact import build_pact_from_args, add_pact_arguments, normalisation
import os.path as osp
from dataset import MOTSDataSet as MOTSDataSet_normal
from dataset import MOTSValDataSet, my_collate
import timeit
from tensorboardX import SummaryWriter
import loss_functions.loss_2D as loss
from engine import Engine
import torch.cuda.amp as amp
from sklearn.metrics import f1_score, confusion_matrix
from torch.utils.data import DataLoader
from utils.helper import str2bool, str2val
from utils.image_pool import ImagePool
import os
from torch.optim.lr_scheduler import LambdaLR
from functools import partial

start = timeit.default_timer()
os.environ["TOKENIZERS_PARALLELISM"] = "false"
warnings.filterwarnings('ignore')


clip_normalize = T.Normalize(
    mean=[0.48145466, 0.4578275, 0.40821073], 
    std=[0.26862954, 0.26130258, 0.27577711]
)

def one_hot_2D(targets,C = 2):
    '''
    creates one hot vectors for the targets; C = 2 because we are taking loss (BCE) for foreground and background pixels 
    '''
    targets_extend=targets.clone()
    targets_extend.unsqueeze_(1) # convert to Nx1xHxW
    one_hot = torch.cuda.FloatTensor(targets_extend.size(0), C, targets_extend.size(2), targets_extend.size(3)).zero_()
    one_hot.scatter_(1, targets_extend, 1)
    return one_hot


def get_arguments():
    # first parser to grab config file path
    base_parser = argparse.ArgumentParser(add_help=False)
    base_parser.add_argument("--config", type=str, required=True, help="Path to config file")
    args_config, _ = base_parser.parse_known_args()

    # read cfg
    config = configparser.ConfigParser()
    config.read(args_config.config)

    # flatten sections into a dict
    cfg_dict = {}
    for section in config.sections():
        for key, val in config[section].items():
            cfg_dict[key] = str2val(val)

    # main parser with defaults from cfg
    parser = argparse.ArgumentParser(description="Train PACT (or a PACT ablation) on partially annotated patches")

    # -------------------------
    # GENERAL
    # -------------------------
    parser.add_argument("--config", type=str, default=args_config.config, help="Path to config file")
    parser.add_argument("--gpu", type=str, default=cfg_dict.get("gpu", "0"))
    parser.add_argument("--num_gpus", type=int, default=cfg_dict.get("num_gpus", 1))
    parser.add_argument("--local_rank", type=int, default=cfg_dict.get("local_rank", 0))
    parser.add_argument("--FP16", type=bool, default=cfg_dict.get("FP16", False))
    parser.add_argument("--random_seed", type=int, default=cfg_dict.get("random_seed", 1234))
    parser.add_argument("--is_training", type=bool, default=cfg_dict.get("is_training", True))

    # -------------------------
    # TRAIN
    # -------------------------
    parser.add_argument("--trainset_dir", type=str, default=cfg_dict.get("trainset_dir"))
    parser.add_argument("--data_fraction", type=float, default=cfg_dict.get("data_fraction"))
    parser.add_argument("--valset_dir", type=str, default=cfg_dict.get("valset_dir"))
    parser.add_argument("--train_list", type=str, default=cfg_dict.get("train_list"))
    parser.add_argument("--val_list", type=str, default=cfg_dict.get("val_list"))
    parser.add_argument("--snapshot_dir", type=str, default=cfg_dict.get("save_train_dir"))

    parser.add_argument("--num_epochs", type=int, default=cfg_dict.get("num_epochs", 100))
    parser.add_argument("--batch_size", type=int, default=cfg_dict.get("train_batch_size", 4))
    parser.add_argument("--learning_rate", type=float, default=cfg_dict.get("learning_rate", 0.001))
    parser.add_argument("--weight_decay", type=float, default=cfg_dict.get("weight_decay", 0.0005))
    parser.add_argument("--momentum", type=float, default=cfg_dict.get("momentum", 0.9))
    parser.add_argument("--power", type=float, default=cfg_dict.get("power", 0.9))
    parser.add_argument("--edge_weight", type=float, default=cfg_dict.get("edge_weight", 1.0))

    parser.add_argument("--itrs_each_epoch", type=int, default=cfg_dict.get("itrs_each_epoch", 250))
    parser.add_argument("--patience", type=int, default=cfg_dict.get("patience", 3))
    parser.add_argument("--start_epoch", type=int, default=cfg_dict.get("start_epoch", 0))
    parser.add_argument("--val_pred_every", type=int, default=cfg_dict.get("val_pred_every", 10))

    parser.add_argument("--num_workers", type=int, default=cfg_dict.get("num_workers", 0))

    parser.add_argument("--random_mirror", type=bool, default=cfg_dict.get("random_mirror", True))
    parser.add_argument("--random_scale", type=bool, default=cfg_dict.get("random_scale", True))
    parser.add_argument("--scale", type=bool, default=cfg_dict.get("scale", False))

    parser.add_argument("--reload_path", type=str, default=cfg_dict.get("train_reload_path", ""))
    parser.add_argument("--reload_from_checkpoint", type=bool, default=cfg_dict.get("reload_from_checkpoint", True))

    # -------------------------
    # TEST
    # -------------------------
    parser.add_argument("--testset_dir", type=str, default=cfg_dict.get("testset_dir"))
    parser.add_argument("--test_gt_dir", type=str, default=cfg_dict.get("test_gt_dir"))
    parser.add_argument("--test_output_dir", type=str, default=cfg_dict.get("test_output_dir"))
    parser.add_argument("--save_test_dir", type=str, default=cfg_dict.get("save_test_dir"))
    parser.add_argument("--test_reload_path", type=str, default=cfg_dict.get("test_reload_path"))
    parser.add_argument("--test_batch_size", type=int, default=cfg_dict.get("test_batch_size", 1))
    parser.add_argument("--test_input_size", type=str, default=cfg_dict.get("test_input_size", "512,512"))
    parser.add_argument("--test_big_patch_size", type=str, default=cfg_dict.get("test_big_patch_size", "1024,1024"))

    # -------------------------
    # MODEL
    # -------------------------
    parser.add_argument("--input_size", type=str, default=cfg_dict.get("input_size", "512,512"))
    parser.add_argument("--ignore_label", type=int, default=cfg_dict.get("ignore_label", 255))
    parser.add_argument("--classes", type=str, default=str(cfg_dict.get("classes", [0, 1, 2, 3, 4])))
    add_pact_arguments(parser, cfg_dict)

    return parser


def cosine_warmup_lr(epoch, warmup=10, max_epochs=100):
    if epoch < warmup:
        return (epoch + 1) / (warmup + 1)
    else:
        return 0.5 + 0.5 * math.cos(math.pi * ((epoch - warmup) / (max_epochs - warmup)))


def mask_to_box(tensor):
    tensor = tensor.permute([0,2,3,1]).cpu().numpy()
    rmin = np.zeros((4))
    rmax = np.zeros((4))
    cmin = np.zeros((4))
    cmax = np.zeros((4))

    for ki in range(len(tensor)):
        rows = np.any(tensor[ki], axis=1)
        cols = np.any(tensor[ki], axis=0)

        try:
            rmin[ki], rmax[ki] = np.where(rows)[0][[0, -1]]
            cmin[ki], cmax[ki] = np.where(cols)[0][[0, -1]]
        except:
            rmin[ki], rmax[ki] = 0, 255
            cmin[ki], cmax[ki] = 0, 255

    return rmin.astype(np.uint32), rmax.astype(np.uint32), cmin.astype(np.uint32), cmax.astype(np.uint32)

def get_scale_tensor(pred, rmin, rmax, cmin, cmax):
    if len(pred.shape) == 3:
        return pred[:,rmin:rmax,cmin:cmax].unsqueeze(0)
    else:
        return pred[rmin:rmax, cmin:cmax].unsqueeze(0)

def count_score(preds, labels, rmin, rmax, cmin, cmax):

    Val_F1 = 0
    Val_DICE = 0
    Val_TPR = 0
    Val_PPV = 0
    cnt = 0

    for ki in range(len(preds)):
        cnt += 1
        pred = preds[ki,:,rmin[ki]:rmax[ki],cmin[ki]:cmax[ki]]
        label = labels[ki,:,rmin[ki]:rmax[ki],cmin[ki]:cmax[ki]]

        try:
            Val_DICE += dice_score(pred, label)
            preds1 = pred[1, ...].flatten().detach().cpu().numpy()
            labels1 = label[1, ...].detach().flatten().detach().cpu().numpy()


            preds_bin = (pred[1, ...] > 0.5).float().cpu().numpy()
            labels_bin = label[1, ...].cpu().numpy()
            
            preds1 = preds_bin.flatten()
            labels1 = labels_bin.flatten()

            cnf_matrix = confusion_matrix(preds1, labels1, labels=[0, 1])

            FP = cnf_matrix[1,0]
            FN = cnf_matrix[0,1]
            TP = cnf_matrix[1,1]
            TN = cnf_matrix[0,0]

            FP = FP.astype(float)
            FN = FN.astype(float)
            TP = TP.astype(float)
            TN = TN.astype(float)

            Val_TPR += TP / (TP + FN)
            Val_PPV += TP / (TP + FP) 

            Val_F1 += f1_score(preds1, labels1, labels=[0, 1], average='macro')

        except:
            Val_DICE += 1.
            Val_F1 += 1.
            Val_TPR += 1.
            Val_PPV += 1.

    return Val_F1/cnt, Val_DICE/cnt, Val_TPR/cnt, Val_PPV/cnt

def dice_score(preds, labels):  # on GPU
    assert preds.shape[0] == labels.shape[0], "predict & target batch size don't match"
    predict = preds.contiguous().view(preds.shape[0], -1)
    target = labels.contiguous().view(labels.shape[0], -1)

    num = torch.sum(torch.mul(predict, target), dim=1)
    den = torch.sum(predict, dim=1) + torch.sum(target, dim=1) + 1

    dice = 2 * num / den

    return dice.mean()


def get_loss(images, preds, labels, weight, loss_seg_DICE, loss_seg_CE):
    term_seg_Dice = 0
    term_seg_BCE = 0
    term_all = 0

    term_seg_Dice += loss_seg_DICE.forward(preds, labels, weight)
    term_seg_BCE += loss_seg_CE.forward(preds, labels, weight)
    term_all += (term_seg_Dice + term_seg_BCE)

    return term_seg_Dice, term_seg_BCE, term_all


def TAL_pred(preds, task_id):
    if task_id == 0:
        preds_p2 = preds[:, 0:1, :, :].clone()
        preds_p1 = preds[:, 1:2, :, :].clone() + preds[:, 2:3, :, :].clone() + preds[:, 3:4, :, :].clone() + preds[:, 4:5, :, :].clone() + preds[:, 5:6, :, :].clone()
        new_preds = torch.cat((preds_p1, preds_p2), 1)

    elif task_id == 1:
        preds_p2 = preds[:, 1:2, :, :].clone()
        preds_p1 = preds[:, 0:1, :, :].clone() + preds[:, 2:3, :, :].clone() + preds[:, 3:4, :, :].clone() + preds[:, 4:5, :, :].clone() + preds[:, 5:6, :, :].clone()
        new_preds = torch.cat((preds_p1, preds_p2), 1)

    elif task_id == 2:
        preds_p2 = preds[:, 2:3, :, :].clone()
        preds_p1 = preds[:, 1:2, :, :].clone() + preds[:, 0:1, :, :].clone() + preds[:, 3:4, :, :].clone() + preds[:, 4:5, :, :].clone() + preds[:, 5:6, :, :].clone()
        new_preds = torch.cat((preds_p1, preds_p2), 1)

    elif task_id == 3:
        preds_p2 = preds[:, 3:4, :, :].clone()
        preds_p1 = preds[:, 1:2, :, :].clone() + preds[:, 2:3, :, :].clone() + preds[:, 0:1, :, :].clone() + preds[:, 4:5, :, :].clone() + preds[:, 5:6, :, :].clone()
        new_preds = torch.cat((preds_p1, preds_p2), 1)

    elif task_id == 4:
        preds_p2 = preds[:, 4:5, :, :].clone()
        preds_p1 = preds[:, 1:2, :, :].clone() + preds[:, 2:3, :, :].clone() + preds[:, 3:4, :, :].clone() + preds[:, 0:1, :, :].clone() + preds[:, 5:6, :, :].clone()
        new_preds = torch.cat((preds_p1, preds_p2), 1)

    else:
        preds_p2 = preds[:, 5:6, :, :].clone()
        preds_p1 = preds[:, 1:2, :, :].clone() + preds[:, 2:3, :, :].clone() + preds[:, 3:4, :, :].clone() + preds[:, 4:5, :, :].clone() + preds[:, 0:1, :, :].clone()
        new_preds = torch.cat((preds_p1, preds_p2), 1)

    return new_preds

def make_target(labels, task_id, args):
    """Binary per-task mask -> one-hot target (B, num_classes, H, W)."""
    if not args.naive_multiclass:
        return one_hot_2D(labels.long())
    return one_hot_2D(labels.long() * (task_id + 1), C=args.num_classes)


def fg_pred(preds, task_id, args):
    """Binary foreground of task_id: channel 1 vs 0, or argmax == task_id+1 for the naive model."""
    if not args.naive_multiclass:
        return preds[:, 1, ...] > preds[:, 0, ...]
    return preds.argmax(dim=1) == (task_id + 1)


def main():
    """Create the model and start the training."""
    global clip_normalize
    parser = get_arguments()
    print(parser)

    with Engine(custom_parser=parser) as engine:
        args = parser.parse_args()
        mean, std = normalisation(args.encoder_type, args.encoder_weights)
        clip_normalize = T.Normalize(mean=mean, std=std)
        if args.num_gpus > 1:
            torch.cuda.set_device(args.local_rank)

        writer = SummaryWriter(args.snapshot_dir)

        if args.gpu != 'None' and 'CUDA_VISIBLE_DEVICES' not in os.environ:
            os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu

        h, w = map(int, args.input_size.split(','))
        input_size = (h, w)

        cudnn.benchmark = True
        seed = args.random_seed
        if engine.distributed:
            seed = args.local_rank
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            
        check_wo_gpu = 0
        if not check_wo_gpu:
            device = torch.device('cuda:{}'.format(args.local_rank))
        
        # Create model
        criterion = None
        print(f"Building PACT: encoder={args.encoder_weights}/{args.encoder_type}, "
              f"decoder={args.decoder_type}, naive_multiclass={args.naive_multiclass}")
        model = build_pact_from_args(args)
        model.to(device)

        trainable_params = filter(lambda p: p.requires_grad, model.parameters())
        optimizer = torch.optim.AdamW(trainable_params, args.learning_rate, weight_decay=1e-4)
        lr_scheduler = LambdaLR(optimizer, lr_lambda=partial(cosine_warmup_lr, warmup=10, max_epochs=args.num_epochs))
        
        if not check_wo_gpu:
            if args.FP16:
                print("Note: Using FP16 during training************")
                model, optimizer = amp.initialize(model, optimizer, opt_level="O1")

            if args.num_gpus > 1:
                model = engine.data_parallel(model)

        # load checkpoint
        if args.reload_from_checkpoint:
            print('loading from checkpoint: {}'.format(args.reload_path))
            if os.path.exists(args.reload_path):
                if args.FP16:
                    checkpoint = torch.load(args.reload_path, map_location=torch.device('cpu'))
                    model.load_state_dict(checkpoint['model'])
                    optimizer.load_state_dict(checkpoint['optimizer'])
                    amp.load_state_dict(checkpoint['amp'])
                else:
                    model.load_state_dict(torch.load(args.reload_path, map_location=torch.device('cpu')))
            else:
                print('File not exists in the reload path: {}'.format(args.reload_path))

        if not check_wo_gpu:
            weights = [1., 10.]
            class_weights = torch.FloatTensor(weights).cuda()
            loss_seg_DICE = loss.DiceLoss4MOTS(num_classes=args.num_classes).to(device)
            loss_seg_CE = loss.CELoss4MOTS(num_classes=args.num_classes, ignore_index=255).to(device)
        else:
            weights = [1., 10.]
            class_weights = torch.FloatTensor(weights)
            loss_seg_DICE = loss.DiceLoss4MOTS(num_classes=args.num_classes)
            loss_seg_CE = loss.CELoss4MOTS(num_classes=args.num_classes, ignore_index=255)


        if not os.path.exists(args.snapshot_dir):
            os.makedirs(args.snapshot_dir)

        edge_weight = args.edge_weight

        trainloader = DataLoader(
            MOTSDataSet_normal(args.trainset_dir, args.train_list, max_iters=args.itrs_each_epoch * args.batch_size,
                        crop_size=input_size, scale=args.random_scale, mirror=args.random_mirror,
                        edge_weight=edge_weight),batch_size=4,shuffle=True,num_workers=4)

        valloader = DataLoader(
            MOTSValDataSet(args.valset_dir, args.val_list, max_iters=args.itrs_each_epoch * args.batch_size,
                           crop_size=input_size, scale=args.random_scale, mirror=args.random_mirror,
                           edge_weight=edge_weight),batch_size=4,shuffle=True,num_workers=4)
        
        all_tr_loss = []
        all_va_loss = []
        train_loss_MA = None
        val_loss_MA = None

        val_best = float('-inf')
        train_best_loss = float('inf')


        for epoch in range(0,args.num_epochs):
            model.train()
            # create multi-task image pool
            task0_pool_image = ImagePool(8); task0_pool_mask = ImagePool(8); task0_pool_weight = ImagePool(8); task0_scale = []
            task1_pool_image = ImagePool(8); task1_pool_mask = ImagePool(8); task1_pool_weight = ImagePool(8); task1_scale = []
            task2_pool_image = ImagePool(8); task2_pool_mask = ImagePool(8); task2_pool_weight = ImagePool(8); task2_scale = []
            task3_pool_image = ImagePool(8); task3_pool_mask = ImagePool(8); task3_pool_weight = ImagePool(8); task3_scale = []
            task4_pool_image = ImagePool(8); task4_pool_mask = ImagePool(8); task4_pool_weight = ImagePool(8); task4_scale = []

            if epoch < args.start_epoch:
                continue

            if engine.distributed:
                torch.grid_sampler.set_epoch(epoch)

            epoch_loss = []
            
            batch_size = args.batch_size
            task_num = 5
            each_loss = torch.zeros((task_num)).cuda()
            count_batch = torch.zeros((task_num)).cuda()
            loss_weight = torch.ones((task_num)).cuda()

            for iter, batch in enumerate(trainloader):

                'dataloader'
                imgs = batch[0].cuda()
                lbls = batch[1].cuda()
                wt = batch[2].cuda().float()
                volumeName = batch[3]
                t_ids = batch[4].cuda()
                s_ids = batch[5]

                sum_loss = 0

                for ki in range(len(imgs)):
                    now_task = t_ids[ki]
                    if now_task == 0:
                        task0_pool_image.add(imgs[ki].unsqueeze(0))
                        task0_pool_mask.add(lbls[ki].unsqueeze(0))
                        task0_pool_weight.add(wt[ki].unsqueeze(0))
                        task0_scale.append((s_ids[ki]))
                    elif now_task == 1:
                        task1_pool_image.add(imgs[ki].unsqueeze(0))
                        task1_pool_mask.add(lbls[ki].unsqueeze(0))
                        task1_pool_weight.add(wt[ki].unsqueeze(0))
                        task1_scale.append((s_ids[ki]))
                    elif now_task == 2:
                        task2_pool_image.add(imgs[ki].unsqueeze(0))
                        task2_pool_mask.add(lbls[ki].unsqueeze(0))
                        task2_pool_weight.add(wt[ki].unsqueeze(0))
                        task2_scale.append((s_ids[ki]))
                    elif now_task == 3:
                        task3_pool_image.add(imgs[ki].unsqueeze(0))
                        task3_pool_mask.add(lbls[ki].unsqueeze(0))
                        task3_pool_weight.add(wt[ki].unsqueeze(0))
                        task3_scale.append((s_ids[ki]))
                    elif now_task == 4:
                        task4_pool_image.add(imgs[ki].unsqueeze(0))
                        task4_pool_mask.add(lbls[ki].unsqueeze(0))
                        task4_pool_weight.add(wt[ki].unsqueeze(0))
                        task4_scale.append((s_ids[ki]))

                # --- Task 0 ---
                if task0_pool_image.num_imgs >= batch_size:
                    images = task0_pool_image.query(batch_size)
                    labels = task0_pool_mask.query(batch_size)
                    wts = task0_pool_weight.query(batch_size)
                    scales = torch.ones(batch_size).cuda()
                    for bi in range(len(scales)):
                        scales[bi] = task0_scale.pop(0)

                    images_normed = clip_normalize(images)
                    task_ids = torch.full((batch_size,), 0, dtype=torch.long, device=device)
                    preds = model(pixel_values=images_normed, task_ids=task_ids, device=device)

                    labels = make_target(labels, 0, args)
                    weight = edge_weight**wts

                    term_seg_Dice, term_seg_BCE, term_all = get_loss(images, preds, labels, weight, loss_seg_DICE, loss_seg_CE)

                    each_loss[0] += term_all
                    count_batch[0] += 1

                    reduce_Dice = engine.all_reduce_tensor(term_seg_Dice)
                    reduce_BCE = engine.all_reduce_tensor(term_seg_BCE)
                    reduce_all = engine.all_reduce_tensor(term_all)

                    optimizer.zero_grad()
                    reduce_all.backward()
                    optimizer.step()

                    epoch_loss.append(float(reduce_all))

                    if (args.local_rank == 0):
                        print('Epoch {}: {}/{}, lr = {:.4}, Dice = {:.4}, BCE = {:.4}, loss_Sum = {:.4}'.format( \
                                epoch, iter, len(trainloader), optimizer.param_groups[0]['lr'], reduce_Dice.item(),
                                reduce_BCE.item(), reduce_all.item()))

                # --- Task 1 ---
                if task1_pool_image.num_imgs >= batch_size:
                    images = task1_pool_image.query(batch_size)
                    labels = task1_pool_mask.query(batch_size)
                    wts = task1_pool_weight.query(batch_size)
                    scales = torch.ones(batch_size).cuda()
                    for bi in range(len(scales)):
                        scales[bi] = task1_scale.pop(0)
                    weight = edge_weight**wts
                    
                    images_normed = clip_normalize(images)
                    task_ids = torch.full((batch_size,), 1, dtype=torch.long, device=device)
                    preds = model(pixel_values=images_normed, task_ids=task_ids, device=device)

                    labels = make_target(labels, 1, args)

                    term_seg_Dice, term_seg_BCE, term_all = get_loss(images, preds, labels, weight, loss_seg_DICE, loss_seg_CE)

                    each_loss[1] += term_all
                    count_batch[1] += 1

                    reduce_Dice = engine.all_reduce_tensor(term_seg_Dice)
                    reduce_BCE = engine.all_reduce_tensor(term_seg_BCE)
                    reduce_all = engine.all_reduce_tensor(term_all)

                    optimizer.zero_grad()
                    reduce_all.backward()
                    optimizer.step()

                    epoch_loss.append(float(reduce_all))

                    if (args.local_rank == 0):
                        print('Epoch {}: {}/{}, lr = {:.4}, Dice = {:.4}, BCE = {:.4}, loss_Sum = {:.4}'.format( \
                                epoch, iter, len(trainloader), optimizer.param_groups[0]['lr'], reduce_Dice.item(),
                                reduce_BCE.item(), reduce_all.item()))

                # --- Task 2 ---
                if task2_pool_image.num_imgs >= batch_size:
                    images = task2_pool_image.query(batch_size)
                    labels = task2_pool_mask.query(batch_size)
                    wts = task2_pool_weight.query(batch_size)
                    weight = edge_weight ** wts
                    scales = torch.ones(batch_size).cuda()
                    for bi in range(len(scales)):
                        scales[bi] = task2_scale.pop(0)
                    
                    images_normed = clip_normalize(images)
                    task_ids = torch.full((batch_size,), 2, dtype=torch.long, device=device)
                    preds = model(pixel_values=images_normed, task_ids=task_ids, device=device)

                    labels = make_target(labels, 2, args)
                    weight = edge_weight**wts

                    term_seg_Dice, term_seg_BCE, term_all = get_loss(images, preds, labels, weight, loss_seg_DICE, loss_seg_CE)

                    each_loss[2] += term_all
                    count_batch[2] += 1

                    reduce_Dice = engine.all_reduce_tensor(term_seg_Dice)
                    reduce_BCE = engine.all_reduce_tensor(term_seg_BCE)
                    reduce_all = engine.all_reduce_tensor(term_all)

                    optimizer.zero_grad()
                    reduce_all.backward()
                    optimizer.step()

                    epoch_loss.append(float(reduce_all))

                    if (args.local_rank == 0):
                        print('Epoch {}: {}/{}, lr = {:.4}, Dice = {:.4}, BCE = {:.4}, loss_Sum = {:.4}'.format( \
                                epoch, iter, len(trainloader), optimizer.param_groups[0]['lr'], reduce_Dice.item(),
                                reduce_BCE.item(), reduce_all.item()))

                # --- Task 3 ---
                if task3_pool_image.num_imgs >= batch_size:
                    images = task3_pool_image.query(batch_size)
                    labels = task3_pool_mask.query(batch_size)
                    wts = task3_pool_weight.query(batch_size)
                    scales = torch.ones(batch_size).cuda()
                    for bi in range(len(scales)):
                        scales[bi] = task3_scale.pop(0)
                    
                    images_normed = clip_normalize(images)
                    task_ids = torch.full((batch_size,), 3, dtype=torch.long, device=device)
                    preds = model(pixel_values=images_normed, task_ids=task_ids, device=device)
                    
                    labels = make_target(labels, 3, args)
                    weight = edge_weight**wts

                    term_seg_Dice, term_seg_BCE, term_all = get_loss(images, preds, labels, weight, loss_seg_DICE, loss_seg_CE)

                    each_loss[3] += term_all
                    count_batch[3] += 1

                    reduce_Dice = engine.all_reduce_tensor(term_seg_Dice)
                    reduce_BCE = engine.all_reduce_tensor(term_seg_BCE)
                    reduce_all = engine.all_reduce_tensor(term_all)

                    optimizer.zero_grad()
                    reduce_all.backward()
                    optimizer.step()

                    epoch_loss.append(float(reduce_all))

                    if (args.local_rank == 0):
                        print('Epoch {}: {}/{}, lr = {:.4}, Dice = {:.4}, BCE = {:.4}, loss_Sum = {:.4}'.format( \
                                epoch, iter, len(trainloader), optimizer.param_groups[0]['lr'], reduce_Dice.item(),
                                reduce_BCE.item(), reduce_all.item()))

                # --- Task 4 ---
                if task4_pool_image.num_imgs >= batch_size:
                    images = task4_pool_image.query(batch_size)
                    labels = task4_pool_mask.query(batch_size)
                    wts = task4_pool_weight.query(batch_size)
                    scales = torch.ones(batch_size).cuda()
                    for bi in range(len(scales)):
                        scales[bi] = task4_scale.pop(0)
                    
                    images_normed = clip_normalize(images)
                    task_ids = torch.full((batch_size,), 4, dtype=torch.long, device=device)
                    preds = model(pixel_values=images_normed, task_ids=task_ids, device=device)
            
                    labels = make_target(labels, 4, args)
                    weight = edge_weight**wts

                    term_seg_Dice, term_seg_BCE, term_all = get_loss(images, preds, labels, weight, loss_seg_DICE, loss_seg_CE)


                    reduce_Dice = engine.all_reduce_tensor(term_seg_Dice)
                    reduce_BCE = engine.all_reduce_tensor(term_seg_BCE)
                    reduce_all = engine.all_reduce_tensor(term_all)

                    optimizer.zero_grad()
                    reduce_all.backward()
                    optimizer.step()

                    each_loss[4] += term_all
                    count_batch[4] += 1

                    epoch_loss.append(float(reduce_all))

                    if (args.local_rank == 0):
                        print('Epoch {}: {}/{}, lr = {:.4}, Dice = {:.4}, BCE = {:.4}, loss_Sum = {:.4}'.format( \
                                epoch, iter, len(trainloader), optimizer.param_groups[0]['lr'], reduce_Dice.item(),
                                reduce_BCE.item(), reduce_all.item()))

                        
            epoch_loss = np.mean(epoch_loss)

            all_tr_loss.append(epoch_loss)

            if (args.local_rank == 0):
                print('Epoch_sum {}: lr = {:.4}, loss_Sum = {:.4}'.format(epoch, optimizer.param_groups[0]['lr'],
                                                                          epoch_loss.item()))
                writer.add_scalar('learning_rate', optimizer.param_groups[0]['lr'], epoch)
                writer.add_scalar('Train_loss', epoch_loss.item(), epoch)


            # --- VALIDATION LOOP ---
            if (epoch >= 0) and (args.local_rank == 0) and (((epoch % 10 == 0) and (epoch >= 800)) or (epoch % 1 == 0)):
                print('save validation image ...')

                model.eval()
                task0_pool_image = ImagePool(8); task0_pool_mask = ImagePool(8); task0_scale = []
                task1_pool_image = ImagePool(8); task1_pool_mask = ImagePool(8); task1_scale = []
                task2_pool_image = ImagePool(8); task2_pool_mask = ImagePool(8); task2_scale = []
                task3_pool_image = ImagePool(8); task3_pool_mask = ImagePool(8); task3_scale = []
                task4_pool_image = ImagePool(8); task4_pool_mask = ImagePool(8); task4_scale = []

                val_loss = np.zeros((5)); val_F1 = np.zeros((5)); val_Dice = np.zeros((5)); val_TPR = np.zeros((5)); val_PPV = np.zeros((5)); cnt = np.zeros((5))
                
                task_image_saved = {0: False, 1: False, 2: False, 3: False, 4: False}

                for iter, batch in enumerate(valloader):
                    imgs = batch[0].to(device)
                    lbls = batch[1].to(device)
                    wt = batch[2].to(device).float()
                    t_ids = batch[4].to(device)
                    s_ids = batch[5]

                    for ki in range(len(imgs)):
                        now_task = t_ids[ki]
                        if now_task == 0:
                            task0_pool_image.add(imgs[ki].unsqueeze(0)); task0_pool_mask.add(lbls[ki].unsqueeze(0)); task0_scale.append((s_ids[ki]))
                        elif now_task == 1:
                            task1_pool_image.add(imgs[ki].unsqueeze(0)); task1_pool_mask.add(lbls[ki].unsqueeze(0)); task1_scale.append((s_ids[ki]))
                        elif now_task == 2:
                            task2_pool_image.add(imgs[ki].unsqueeze(0)); task2_pool_mask.add(lbls[ki].unsqueeze(0)); task2_scale.append((s_ids[ki]))
                        elif now_task == 3:
                            task3_pool_image.add(imgs[ki].unsqueeze(0)); task3_pool_mask.add(lbls[ki].unsqueeze(0)); task3_scale.append((s_ids[ki]))
                        elif now_task == 4:
                            task4_pool_image.add(imgs[ki].unsqueeze(0)); task4_pool_mask.add(lbls[ki].unsqueeze(0)); task4_scale.append((s_ids[ki]))

                    output_folder = os.path.join(args.snapshot_dir, 'val_samples', str(epoch))
                    if not os.path.exists(output_folder): os.makedirs(output_folder)
                    
                    optimizer.zero_grad()

                    # --- Validate Task 0 ---
                    if task0_pool_image.num_imgs >= batch_size:
                        images = task0_pool_image.query(batch_size); labels = task0_pool_mask.query(batch_size)
                        now_task = torch.tensor(0)
                        scales = torch.ones(batch_size).to(device)
                        for bi in range(len(scales)): scales[bi] = task0_scale.pop(0)
                        
                        images_normed = clip_normalize(images)
                        task_ids = torch.full((batch_size,), 0, dtype=torch.long, device=device)
                        preds = model(pixel_values=images_normed, task_ids=task_ids, device=device)
                        
                        now_preds = fg_pred(preds, 0, args)
                        now_preds_onehot = one_hot_2D(now_preds.long())
                        labels_onehot = one_hot_2D(labels.long())
                        rmin, rmax, cmin, cmax = mask_to_box(images)
                        F1, DICE, TPR, PPV = count_score(now_preds_onehot, labels_onehot, rmin, rmax, cmin, cmax)
                        val_F1[0] += F1; val_Dice[0] += DICE; val_TPR[0] += TPR; val_PPV[0] += PPV; cnt[0] += 1

                        if not task_image_saved[0]:
                            pi = 0
                            prediction = fg_pred(preds, 0, args)[pi]
                            out_image = images[pi, ...].permute([1, 2, 0]).detach().cpu().numpy()
                            img = (out_image - out_image.min())/ (out_image.max() - out_image.min())
                            plt.imsave(os.path.join(output_folder, 'Task0_sample_image.png'), img)
                            plt.imsave(os.path.join(output_folder, 'Task0_sample_mask.png'), labels[pi, ...].detach().cpu().numpy())
                            plt.imsave(os.path.join(output_folder, 'Task0_sample_pred.png'), prediction.detach().cpu().numpy())
                            task_image_saved[0] = True

                    # --- Validate Task 1 ---
                    if task1_pool_image.num_imgs >= batch_size:
                        images = task1_pool_image.query(batch_size); labels = task1_pool_mask.query(batch_size)
                        scales = torch.ones(batch_size).to(device)
                        for bi in range(len(scales)): scales[bi] = task1_scale.pop(0)
                        
                        images_normed = clip_normalize(images)
                        task_ids = torch.full((batch_size,), 1, dtype=torch.long, device=device)
                        preds = model(pixel_values=images_normed, task_ids=task_ids, device=device)
                        
                        now_task = torch.tensor(1)
                        now_preds = fg_pred(preds, 1, args)
                        now_preds_onehot = one_hot_2D(now_preds.long()); labels_onehot = one_hot_2D(labels.long())
                        rmin, rmax, cmin, cmax = mask_to_box(images)
                        F1, DICE, TPR, PPV = count_score(now_preds_onehot, labels_onehot, rmin, rmax, cmin, cmax)
                        val_F1[1] += F1; val_Dice[1] += DICE; val_TPR[1] += TPR; val_PPV[1] += PPV; cnt[1] += 1

                        if not task_image_saved[1]:
                            pi = 0
                            prediction = fg_pred(preds, 1, args)[pi]
                            out_image = images[pi, ...].permute([1, 2, 0]).detach().cpu().numpy()
                            img = (out_image - out_image.min())/ (out_image.max() - out_image.min())
                            plt.imsave(os.path.join(output_folder, 'Task1_sample_image.png'), img)
                            plt.imsave(os.path.join(output_folder, 'Task1_sample_mask.png'), labels[pi, ...].detach().cpu().numpy())
                            plt.imsave(os.path.join(output_folder, 'Task1_sample_pred.png'), prediction.detach().cpu().numpy())
                            task_image_saved[1] = True

                    # --- Validate Task 2 ---
                    if task2_pool_image.num_imgs >= batch_size:
                        images = task2_pool_image.query(batch_size); labels = task2_pool_mask.query(batch_size)
                        scales = torch.ones(batch_size).to(device)
                        for bi in range(len(scales)): scales[bi] = task2_scale.pop(0)
                        
                        images_normed = clip_normalize(images)
                        task_ids = torch.full((batch_size,), 2, dtype=torch.long, device=device)
                        preds = model(pixel_values=images_normed, task_ids=task_ids, device=device)
                        
                        now_task = torch.tensor(2)
                        now_preds = fg_pred(preds, 2, args)
                        now_preds_onehot = one_hot_2D(now_preds.long()); labels_onehot = one_hot_2D(labels.long())
                        rmin, rmax, cmin, cmax = mask_to_box(images)
                        F1, DICE, TPR, PPV = count_score(now_preds_onehot, labels_onehot, rmin, rmax, cmin, cmax)
                        val_F1[2] += F1; val_Dice[2] += DICE; val_TPR[2] += TPR; val_PPV[2] += PPV; cnt[2] += 1

                        if not task_image_saved[2]:
                            pi = 0
                            prediction = fg_pred(preds, 2, args)[pi]
                            out_image = images[pi, ...].permute([1, 2, 0]).detach().cpu().numpy()
                            img = (out_image - out_image.min())/ (out_image.max() - out_image.min())
                            plt.imsave(os.path.join(output_folder, 'Task2_sample_image.png'), img)
                            plt.imsave(os.path.join(output_folder, 'Task2_sample_mask.png'), labels[pi, ...].detach().cpu().numpy())
                            plt.imsave(os.path.join(output_folder, 'Task2_sample_pred.png'), prediction.detach().cpu().numpy())
                            task_image_saved[2] = True

                    # --- Validate Task 3 ---
                    if task3_pool_image.num_imgs >= batch_size:
                        images = task3_pool_image.query(batch_size); labels = task3_pool_mask.query(batch_size)
                        scales = torch.ones(batch_size).to(device)
                        for bi in range(len(scales)): scales[bi] = task3_scale.pop(0)
                        
                        images_normed = clip_normalize(images)
                        task_ids = torch.full((batch_size,), 3, dtype=torch.long, device=device)
                        preds = model(pixel_values=images_normed, task_ids=task_ids, device=device)
                        
                        now_task = torch.tensor(3)
                        now_preds = fg_pred(preds, 3, args)
                        now_preds_onehot = one_hot_2D(now_preds.long()); labels_onehot = one_hot_2D(labels.long())
                        rmin, rmax, cmin, cmax = mask_to_box(images)
                        F1, DICE, TPR, PPV = count_score(now_preds_onehot, labels_onehot, rmin, rmax, cmin, cmax)
                        val_F1[3] += F1; val_Dice[3] += DICE; val_TPR[3] += TPR; val_PPV[3] += PPV; cnt[3] += 1

                        if not task_image_saved[3]:
                            pi = 0
                            prediction = fg_pred(preds, 3, args)[pi]
                            out_image = images[pi, ...].permute([1, 2, 0]).detach().cpu().numpy()
                            img = (out_image - out_image.min())/ (out_image.max() - out_image.min())
                            plt.imsave(os.path.join(output_folder, 'Task3_sample_image.png'), img)
                            plt.imsave(os.path.join(output_folder, 'Task3_sample_mask.png'), labels[pi, ...].detach().cpu().numpy())
                            plt.imsave(os.path.join(output_folder, 'Task3_sample_pred.png'), prediction.detach().cpu().numpy())
                            task_image_saved[3] = True

                    # --- Validate Task 4 ---
                    if task4_pool_image.num_imgs >= batch_size:
                        images = task4_pool_image.query(batch_size); labels = task4_pool_mask.query(batch_size)
                        scales = torch.ones(batch_size).to(device)
                        for bi in range(len(scales)): scales[bi] = task4_scale.pop(0)
                        
                        images_normed = clip_normalize(images)
                        task_ids = torch.full((batch_size,), 4, dtype=torch.long, device=device)
                        preds = model(pixel_values=images_normed, task_ids=task_ids, device=device)
                        
                        now_task = torch.tensor(4)
                        now_preds = fg_pred(preds, 4, args)
                        now_preds_onehot = one_hot_2D(now_preds.long()); labels_onehot = one_hot_2D(labels.long())
                        rmin, rmax, cmin, cmax = mask_to_box(images)
                        F1, DICE, TPR, PPV = count_score(now_preds_onehot, labels_onehot, rmin, rmax, cmin, cmax)
                        val_F1[4] += F1; val_Dice[4] += DICE; val_TPR[4] += TPR; val_PPV[4] += PPV; cnt[4] += 1

                        if not task_image_saved[4]:
                            pi = 0
                            prediction = fg_pred(preds, 4, args)[pi]
                            out_image = images[pi, ...].permute([1, 2, 0]).detach().cpu().numpy()
                            img = (out_image - out_image.min())/ (out_image.max() - out_image.min())
                            plt.imsave(os.path.join(output_folder, 'Task4_sample_image.png'), img)
                            plt.imsave(os.path.join(output_folder, 'Task4_sample_mask.png'), labels[pi, ...].detach().cpu().numpy())
                            plt.imsave(os.path.join(output_folder, 'Task4_sample_pred.png'), prediction.detach().cpu().numpy())
                            task_image_saved[4] = True

                avg_val_F1 = val_F1 / cnt; avg_val_Dice = val_Dice / cnt; avg_val_TPR = val_TPR / cnt; avg_val_PPV = val_PPV / cnt

                print('Validate \n 0dt_f1={:.4} 0dt_dsc={:.4} 0dt_tpr={:.4} 0dt_ppv={:.4}'
                      ' \n 1glom_f1={:.4} 1glom_dsc={:.4} 1glom_tpr={:.4} 1glom_ppv={:.4}\n'
                      ' \n 2pt_f1={:.4} 2pt_dsc={:.4} 2pt_tpr={:.4} 2pt_ppv={:.4}\n'
                      ' \n 3vs_f1={:.4} 3vs_dsc={:.4} 3vs_tpr={:.4} 3vs_ppv={:.4}\n'
                      ' \n 4ptc_f1={:.4} 4ptc_dsc={:.4} 4ptc_tpr={:.4} 4ptc_ppv={:.4}\n'
                      .format(avg_val_F1[0].item(), avg_val_Dice[0].item(), avg_val_TPR[0].item(), avg_val_PPV[0].item(),
                              avg_val_F1[1].item(), avg_val_Dice[1].item(), avg_val_TPR[1].item(), avg_val_PPV[1].item(),
                              avg_val_F1[2].item(), avg_val_Dice[2].item(), avg_val_TPR[2].item(), avg_val_PPV[2].item(),
                              avg_val_F1[3].item(), avg_val_Dice[3].item(), avg_val_TPR[3].item(), avg_val_PPV[3].item(),
                              avg_val_F1[4].item(), avg_val_Dice[4].item(), avg_val_TPR[4].item(), avg_val_PPV[4].item()))

                df = pd.DataFrame(columns = ['task','F1','Dice','TPR','PPV'])
                df.loc[0] = ['0dt', avg_val_F1[0].item(), avg_val_Dice[0].item(), avg_val_TPR[0].item(), avg_val_PPV[0].item()]
                df.loc[1] = ['1glom', avg_val_F1[1].item(), avg_val_Dice[1].item(), avg_val_TPR[1].item(), avg_val_PPV[1].item()]
                df.loc[2] = ['2pt', avg_val_F1[2].item(), avg_val_Dice[2].item(), avg_val_TPR[2].item(), avg_val_PPV[2].item()]
                df.loc[3] = ['3vessels', avg_val_F1[3].item(), avg_val_Dice[3].item(), avg_val_TPR[3].item(), avg_val_PPV[3].item()]
                df.loc[4] = ['4ptc', avg_val_F1[4].item(), avg_val_Dice[4].item(), avg_val_TPR[4].item(), avg_val_PPV[4].item()]
                df.to_csv(os.path.join(output_folder,'validation_result.csv'))

                # 1. Track and Save Best Train Loss
                if epoch == 0 or epoch_loss < train_best_loss:
                    best_train_epoch = epoch
                    train_best_loss = epoch_loss
                    print('New best train loss epoch: ', best_train_epoch)
                    
                    # Define a static filename for the best train model
                    train_save_name = 'best_train_loss.pth'
                    train_save_path = osp.join(args.snapshot_dir, train_save_name)
                    
                    # SAVE DIRECTLY TO DISK OVERWRITING THE OLD ONE
                    if args.FP16:
                        checkpoint = { 'model': model.state_dict(), 'optimizer': optimizer.state_dict(), 'amp': amp.state_dict() }
                        torch.save(checkpoint, train_save_path)
                    else: 
                        torch.save(model.state_dict(), train_save_path)

                # 2. Track and Save Best Validation F1
                mean_val_F1 = np.mean(avg_val_F1)
                if epoch == 0 or mean_val_F1 > val_best:
                    best_val_epoch = epoch
                    val_best = mean_val_F1
                    print('New best val epoch: ', best_val_epoch)
                    
                    # Define a static filename for the best val model
                    val_save_name = 'best_val_f1.pth'
                    val_save_path = osp.join(args.snapshot_dir, val_save_name)
                    
                    # SAVE DIRECTLY TO DISK OVERWRITING THE OLD ONE
                    if args.FP16:
                        checkpoint = { 'model': model.state_dict(), 'optimizer': optimizer.state_dict(), 'amp': amp.state_dict() }
                        torch.save(checkpoint, val_save_path)
                    else: 
                        torch.save(model.state_dict(), val_save_path)

            lr_scheduler.step()
        end = timeit.default_timer()
        print(end - start, 'seconds')
        
        
if __name__ == '__main__':
    main()
