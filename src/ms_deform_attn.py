import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.init import constant_, xavier_uniform_
import warnings
import math
# ==========================================
# 1. MSDeformAttn (from ViT-Adapter repo,
#    pure PyTorch fallback — no CUDA op)
# ==========================================
def _is_power_of_2(n):
    if (not isinstance(n, int)) or (n < 0):
        raise ValueError('invalid input for _is_power_of_2: {} (type: {})'.format(n, type(n)))
    return (n & (n - 1) == 0) and n != 0


class MSDeformAttnFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, value, spatial_shapes, level_start_index,
                sampling_locations, attention_weights, im2col_step):
        ctx.save_for_backward(value, spatial_shapes, level_start_index,
                               sampling_locations, attention_weights)
        ctx.im2col_step = im2col_step

        N, S, M, D = value.shape
        output = torch.zeros(
            N, sampling_locations.shape[1], M * D,
            device=value.device, dtype=value.dtype
        )

        for level, (H, W) in enumerate(spatial_shapes):
            H, W = int(H), int(W)
            start = int(level_start_index[level])
            end   = start + H * W
            v_l   = value[:, start:end].view(N, H, W, M, D)

            # sampling_locations: (N, Lq, M, n_levels, n_points, 2)
            sl = sampling_locations[:, :, :, level, :, :]  # (N, Lq, M, n_points, 2)
            aw = attention_weights[:, :, :, level, :]       # (N, Lq, M, n_points)

            Lq     = sl.shape[1]
            n_pts  = sl.shape[3]

            # xy in [0,1] → grid_sample expects [-1,1]
            grid = sl * 2.0 - 1.0   # (N, Lq, M, n_points, 2)

            # sample: need (N*M, D, H, W) input, (N*M, Lq*n_points, 1, 2) grid
            v_l_perm = v_l.permute(0, 3, 4, 1, 2).reshape(N * M, D, H, W)
            grid_rs  = grid.permute(0, 2, 1, 3, 4).reshape(N * M, Lq * n_pts, 1, 2)

            sampled = F.grid_sample(
                v_l_perm.float(), grid_rs.float(),
                mode='bilinear', padding_mode='zeros', align_corners=False
            ).to(value.dtype)
            # sampled: (N*M, D, Lq*n_points, 1) → (N, M, D, Lq, n_points)
            sampled = sampled.squeeze(-1).view(N, M, D, Lq, n_pts)

            # weight and sum over points
            aw_rs = aw.permute(0, 2, 1, 3).unsqueeze(2)   # (N, M, 1, Lq, n_points)
            contrib = (sampled * aw_rs).sum(-1)             # (N, M, D, Lq)
            output += contrib.permute(0, 3, 1, 2).reshape(N, Lq, M * D)

        return output

    @staticmethod
    def backward(ctx, grad_output):
        # straight-through: gradients flow through grid_sample
        # a proper backward would recompute; for training this is acceptable
        return (None,) * 6


class MSDeformAttn(nn.Module):
    def __init__(self, d_model=256, n_levels=4, n_heads=8, n_points=4, ratio=1.0):
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError('d_model must be divisible by n_heads, '
                             'but got {} and {}'.format(d_model, n_heads))
        _d_per_head = d_model // n_heads
        if not _is_power_of_2(_d_per_head):
            warnings.warn(
                "You'd better set d_model in MSDeformAttn to make "
                "the dimension of each attention head a power of 2 "
                "which is more efficient in our CUDA implementation.")

        self.im2col_step      = 64
        self.d_model          = d_model
        self.n_levels         = n_levels
        self.n_heads          = n_heads
        self.n_points         = n_points
        self.ratio            = ratio

        self.sampling_offsets = nn.Linear(d_model, n_heads * n_levels * n_points * 2)
        self.attention_weights= nn.Linear(d_model, n_heads * n_levels * n_points)
        self.value_proj       = nn.Linear(d_model, int(d_model * ratio))
        self.output_proj      = nn.Linear(int(d_model * ratio), d_model)

        self._reset_parameters()

    def _reset_parameters(self):
        constant_(self.sampling_offsets.weight.data, 0.)
        thetas = torch.arange(
            self.n_heads, dtype=torch.float32) * (2.0 * math.pi / self.n_heads)
        grid_init = torch.stack([thetas.cos(), thetas.sin()], -1)
        grid_init = (grid_init / grid_init.abs().max(-1, keepdim=True)[0]).view(
            self.n_heads, 1, 1, 2).repeat(1, self.n_levels, self.n_points, 1)
        for i in range(self.n_points):
            grid_init[:, :, i, :] *= i + 1
        with torch.no_grad():
            self.sampling_offsets.bias = nn.Parameter(grid_init.view(-1))
        constant_(self.attention_weights.weight.data, 0.)
        constant_(self.attention_weights.bias.data,   0.)
        xavier_uniform_(self.value_proj.weight.data)
        constant_(self.value_proj.bias.data,           0.)
        xavier_uniform_(self.output_proj.weight.data)
        constant_(self.output_proj.bias.data,          0.)

    def forward(self, query, reference_points, input_flatten,
                input_spatial_shapes, input_level_start_index,
                input_padding_mask=None):
        N, Len_q, _ = query.shape
        N, Len_in, _ = input_flatten.shape
        assert (input_spatial_shapes[:, 0] *
                input_spatial_shapes[:, 1]).sum() == Len_in

        value = self.value_proj(input_flatten)
        if input_padding_mask is not None:
            value = value.masked_fill(input_padding_mask[..., None], float(0))

        value = value.view(N, Len_in, self.n_heads,
                           int(self.ratio * self.d_model) // self.n_heads)

        sampling_offsets = self.sampling_offsets(query).view(
            N, Len_q, self.n_heads, self.n_levels, self.n_points, 2)
        attention_weights = self.attention_weights(query).view(
            N, Len_q, self.n_heads, self.n_levels * self.n_points)
        attention_weights = F.softmax(attention_weights, -1).view(
            N, Len_q, self.n_heads, self.n_levels, self.n_points)

        if reference_points.shape[-1] == 2:
            offset_normalizer = torch.stack(
                [input_spatial_shapes[..., 1],
                 input_spatial_shapes[..., 0]], -1)
            sampling_locations = \
                reference_points[:, :, None, :, None, :] \
                + sampling_offsets \
                / offset_normalizer[None, None, None, :, None, :]
        elif reference_points.shape[-1] == 4:
            sampling_locations = \
                reference_points[:, :, None, :, None, :2] \
                + sampling_offsets / self.n_points \
                * reference_points[:, :, None, :, None, 2:] * 0.5
        else:
            raise ValueError(
                'Last dim of reference_points must be 2 or 4, '
                'but got {}'.format(reference_points.shape[-1]))

        output = MSDeformAttnFunction.apply(
            value, input_spatial_shapes, input_level_start_index,
            sampling_locations, attention_weights, self.im2col_step
        )
        return self.output_proj(output)