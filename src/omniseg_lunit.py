"""Omni-Seg with a frozen Lunit ResNet-50 (MoCo v2, TCGA) encoder.

Ablation of omniseg.py: only the encoder changes. The decoder, the hypernetwork
(GAP + one-hot task encoding -> controller -> dynamic 8-8-2 head) and everything
else are the Omni-Seg modules, inherited unchanged and trainable.

Encoder -> Omni-Seg decoder mapping (512x512 input):
    Omni-Seg            Lunit ResNet-50 (frozen)                      trainable 1x1 proj
    bottleneck 256 s16  layer4 2048 s16 (dilated, same weights)       2048 -> 256
    skip3      256 s8   layer2  512 s8                                 512 -> 256
    skip2      128 s4   layer1  256 s4                                 256 -> 128
    skip1       64 s2   stem     64 s2 (conv1-bn1-relu)                 64 -> 64
    skip0       32 s1   none: ResNet has no stride-1 feature, the last decoder
                        stage upsamples without a skip
layer3 (1024, s16) feeds layer4 but is not used as a skip, since layer4 already
occupies stride 16. Images come in as RGB in [0, 1]; the Lunit normalisation is
applied inside forward().

Weights: https://github.com/lunit-io/benchmark-ssl-pathology (release
"pretrained-weights", mocov2_rn50_ep200.torch). Lunit non-commercial licence.
"""
import torch
import torch.nn as nn
from torchvision.models.resnet import Bottleneck, ResNet

from omniseg import unet2D

LUNIT_MEAN = (0.70322989, 0.53606487, 0.66096631)
LUNIT_STD = (0.21716536, 0.26081574, 0.20723464)
# Lunit MoCo v2 ResNet-50 (Kang et al., CVPR 2023), "mocov2_rn50_ep200.torch" from
# https://github.com/lunit-io/benchmark-ssl-pathology/releases ; pass its path explicitly.
DEFAULT_CHECKPOINT = None


class ResNetTrunk(ResNet):
    """Lunit's ResNetTrunk (torchvision ResNet-50 without fc); layer4 dilated to stride 16."""

    def __init__(self):
        super().__init__(Bottleneck, [3, 4, 6, 3], replace_stride_with_dilation=[False, False, True])
        del self.fc

    def forward(self, x):
        stem = self.relu(self.bn1(self.conv1(x)))       # 64,   s2
        l1 = self.layer1(self.maxpool(stem))            # 256,  s4
        l2 = self.layer2(l1)                            # 512,  s8
        l4 = self.layer4(self.layer3(l2))               # 2048, s16
        return stem, l1, l2, l4


class OmniSegLunit(unet2D):
    def __init__(self, num_classes=2, weight_std=False, checkpoint_path=DEFAULT_CHECKPOINT,
                 finetune_encoder=False):
        super().__init__([1, 2, 2, 2, 2], num_classes, weight_std)
        # drop Omni-Seg's own encoder; decoder + hypernetwork modules stay as built by unet2D
        for name in ("conv1", "add_0", "add_1", "layer0", "layer1", "layer2", "layer3", "layer4"):
            delattr(self, name)

        self.encoder = ResNetTrunk()
        if checkpoint_path:
            state = torch.load(checkpoint_path, map_location="cpu")
            print("Lunit MoCo v2 ResNet-50:", self.encoder.load_state_dict(state, strict=True))
        # finetune_encoder=False: whole encoder frozen. True: convolution weights are trained
        # (the training script gives them a lower learning rate); BatchNorm stays frozen.
        self.finetune_encoder = finetune_encoder
        for module in self.encoder.modules():
            is_bn = isinstance(module, nn.BatchNorm2d)
            for p in module.parameters(recurse=False):
                p.requires_grad = finetune_encoder and not is_bn
        self.encoder.eval()

        self.proj4 = nn.Conv2d(2048, 256, kernel_size=1, bias=False)
        self.proj3 = nn.Conv2d(512, 256, kernel_size=1, bias=False)
        self.proj2 = nn.Conv2d(256, 128, kernel_size=1, bias=False)
        self.proj1 = nn.Conv2d(64, 64, kernel_size=1, bias=False)
        self.register_buffer("mean", torch.tensor(LUNIT_MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(LUNIT_STD).view(1, 3, 1, 1), persistent=False)

    def train(self, mode=True):
        super().train(mode)
        self.encoder.eval()  # BatchNorm running statistics stay fixed (frozen and fine-tuned encoder)
        return self

    def forward(self, input, task_id):
        with torch.set_grad_enabled(self.finetune_encoder and torch.is_grad_enabled()):
            stem, l1, l2, l4 = self.encoder((input - self.mean) / self.std)
        skip1, skip2, skip3 = self.proj1(stem), self.proj2(l1), self.proj3(l2)
        x = self.fusionConv(self.proj4(l4))

        # hypernetwork: identical to omniseg.unet2D.forward
        task_encoding = self.encoding_task(task_id)
        task_encoding.unsqueeze_(2).unsqueeze_(2)
        x_feat = self.GAP(x)
        x_cond = torch.cat([x_feat, task_encoding], 1)
        params = self.controller(x_cond)
        params.squeeze_(-1).squeeze_(-1)

        x = self.x8_resb(self.upsamplex2(x) + skip3)
        x = self.x4_resb(self.upsamplex2(x) + skip2)
        x = self.x2_resb(self.upsamplex2(x) + skip1)
        x = self.x1_resb(self.upsamplex2(x))            # no stride-1 skip from ResNet

        head_inputs = self.precls_conv(x)
        N, _, H, W = head_inputs.size()
        head_inputs = head_inputs.reshape(1, -1, H, W)
        weight_nums, bias_nums = [8 * 8, 8 * 8, 8 * 2], [8, 8, 2]
        weights, biases = self.parse_dynamic_params(params, 8, weight_nums, bias_nums)
        logits = self.heads_forward(head_inputs, weights, biases, N)
        return logits.reshape(-1, 2, H, W)


def UNet2D(num_classes=2, weight_std=False, checkpoint_path=DEFAULT_CHECKPOINT, finetune_encoder=False):
    print("Omni-Seg (DynConv 8,8,2) with Lunit MoCo v2 ResNet-50 encoder, "
          + ("fine-tuned (BatchNorm frozen)" if finetune_encoder else "frozen"))
    return OmniSegLunit(num_classes, weight_std, checkpoint_path, finetune_encoder)
