"""PACT: Partial-Annotation Class-conditioned Transformer.

A frozen pathology foundation-model encoder (PLIP, CONCH or UNI), an optional
CNN adapter (spatial prior module + deformable-attention interaction blocks,
following ViT-Adapter), FiLM conditioning on the one-hot vector of the queried
class, and a lightweight Transformer decoder (following CLIPSeg). The model
predicts one binary mask (2 logits: background / class) per queried class.

The CNN-decoder and no-adapter variants used in the ablations are also here.
Use ``build_pact(...)`` to construct any of the configurations.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import CLIPConfig, CLIPModel

from ms_deform_attn import MSDeformAttn

# Input normalisation of each encoder's pre-training.
CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)   # PLIP and CONCH
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)
IMAGENET_MEAN = (0.485, 0.456, 0.406)              # UNI
IMAGENET_STD = (0.229, 0.224, 0.225)


# ==========================================
# CNN adapter: spatial prior module, deformable-attention inputs, interaction block
# ==========================================
class SpatialPriorModule(nn.Module):
    def __init__(self, inplanes=64, embed_dim=768):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, inplanes, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(inplanes), nn.ReLU(inplace=True),
            nn.Conv2d(inplanes, inplanes, 3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(inplanes), nn.ReLU(inplace=True),
            nn.Conv2d(inplanes, inplanes, 3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(inplanes), nn.ReLU(inplace=True),
            nn.MaxPool2d(3, stride=2, padding=1)
        )
        self.layer1 = self._make_layer(inplanes,     inplanes * 2, stride=1)
        self.layer2 = self._make_layer(inplanes * 2, inplanes * 4, stride=2)
        self.layer3 = self._make_layer(inplanes * 4, inplanes * 4, stride=2)
        self.layer4 = self._make_layer(inplanes * 4, inplanes * 4, stride=2)

        self.proj2  = nn.Conv2d(inplanes * 4, embed_dim, 1)
        self.proj3  = nn.Conv2d(inplanes * 4, embed_dim, 1)
        self.proj4  = nn.Conv2d(inplanes * 4, embed_dim, 1)

    def _make_layer(self, in_ch, out_ch, stride):
        return nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, stride=1,      padding=1, bias=False),
            nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True),
        )

    def forward(self, x):
        x       = self.stem(x)
        x       = self.layer1(x)
        x       = self.layer2(x); c2 = x   # (B, 256,  64,  64)
        x       = self.layer3(x); c3 = x   # (B, 256,  32,  32)
        x       = self.layer4(x); c4 = x   # (B, 256,  16,  16)

        c2_flat = self.proj2(c2).flatten(2).transpose(1, 2)  # (B, 4096, 768)
        c3_flat = self.proj3(c3).flatten(2).transpose(1, 2)  # (B, 1024, 768)
        c4_flat = self.proj4(c4).flatten(2).transpose(1, 2)  # (B,  256, 768)

        return torch.cat([c2_flat, c3_flat, c4_flat], dim=1) # (B, 5376, 768)


def deform_inputs(x, patch_size=32):
    B, _, H, W = x.shape
    h,     w     = H // patch_size, W // patch_size   # 16, 16  — ViT grid
    cnn_h, cnn_w = H // 8,          W // 8            # 64, 64  — c2 scale
    cnn_h2,cnn_w2= H // 16,         W // 16           # 32, 32  — c3 scale
    cnn_h3,cnn_w3= H // 32,         W // 32           # 16, 16  — c4 scale

    # --- deform_inputs1: used for CNN -> ViT attention ---
    # query = ViT grid tokens (256)
    # key/value = spatial_features (5376 = 4096 + 1024 + 256)
    # reference points are on the ViT grid
    ref1 = torch.stack(torch.meshgrid(
        torch.linspace(0.5/h, 1-0.5/h, h, device=x.device),
        torch.linspace(0.5/w, 1-0.5/w, w, device=x.device),
        indexing='ij'
    ), dim=-1).reshape(1, h*w, 1, 2).expand(B, -1, -1, -1)

    # spatial shapes describe the 3 levels of spatial_features
    shapes1    = torch.tensor(
        [[cnn_h, cnn_w], [cnn_h2, cnn_w2], [cnn_h3, cnn_w3]],
        device=x.device
    )   # (3, 2)  ->  describes 4096 + 1024 + 256 = 5376 tokens
    start1     = torch.tensor(
        [0, cnn_h*cnn_w, cnn_h*cnn_w + cnn_h2*cnn_w2],
        device=x.device
    )   # level start indices into spatial_features

    # --- deform_inputs2: used for ViT -> CNN attention ---
    # query = spatial_features (5376)
    # key/value = ViT grid tokens (256)
    # reference points are on the CNN multi-scale grid
    ref2_c2 = torch.stack(torch.meshgrid(
        torch.linspace(0.5/cnn_h,  1-0.5/cnn_h,  cnn_h,  device=x.device),
        torch.linspace(0.5/cnn_w,  1-0.5/cnn_w,  cnn_w,  device=x.device),
        indexing='ij'
    ), dim=-1).reshape(1, cnn_h*cnn_w, 1, 2)

    ref2_c3 = torch.stack(torch.meshgrid(
        torch.linspace(0.5/cnn_h2, 1-0.5/cnn_h2, cnn_h2, device=x.device),
        torch.linspace(0.5/cnn_w2, 1-0.5/cnn_w2, cnn_w2, device=x.device),
        indexing='ij'
    ), dim=-1).reshape(1, cnn_h2*cnn_w2, 1, 2)

    ref2_c4 = torch.stack(torch.meshgrid(
        torch.linspace(0.5/cnn_h3, 1-0.5/cnn_h3, cnn_h3, device=x.device),
        torch.linspace(0.5/cnn_w3, 1-0.5/cnn_w3, cnn_w3, device=x.device),
        indexing='ij'
    ), dim=-1).reshape(1, cnn_h3*cnn_w3, 1, 2)

    ref2 = torch.cat([ref2_c2, ref2_c3, ref2_c4], dim=1) \
               .expand(B, -1, -1, -1)   # (B, 5376, 1, 2)

    # spatial shapes describe the ViT grid (single level)
    shapes2 = torch.tensor([[h, w]], device=x.device)   # (1, 2) -> 256 tokens
    start2  = torch.tensor([0], device=x.device)

    return (ref1, shapes1, start1), (ref2, shapes2, start2)


class InteractionBlock(nn.Module):
    def __init__(self, dim=768, num_heads=12, n_points=4,
                 with_cffn=True, init_values=0.1):
        super().__init__()
        self.norm_x   = nn.LayerNorm(dim)
        self.norm_c   = nn.LayerNorm(dim)

        self.attn_vit = MSDeformAttn(d_model=dim, n_levels=3, n_heads=num_heads, n_points=n_points)
        self.attn_cnn = MSDeformAttn(d_model=dim, n_levels=1, n_heads=num_heads, n_points=n_points)

        self.gamma1   = nn.Parameter(init_values * torch.ones(dim))
        self.gamma2   = nn.Parameter(init_values * torch.ones(dim))

        self.with_cffn = with_cffn
        if with_cffn:
            self.ffn       = nn.Sequential(nn.Linear(dim, dim * 4), nn.GELU(), nn.Linear(dim * 4, dim))
            self.norm_ffn  = nn.LayerNorm(dim)
            self.gamma_ffn = nn.Parameter(init_values * torch.ones(dim))

    def forward(self, x, c, cls, blocks, deform_inputs1, deform_inputs2, H, W,
                timm_blocks=False):
        ref1, shapes1, start1 = deform_inputs1
        ref2, shapes2, start2 = deform_inputs2

        x = x + self.gamma1 * self.attn_vit(self.norm_x(x), ref1, c, shapes1, start1)

        hidden = torch.cat([cls, x], dim=1)
        
        intermediate_states = []
        for blk in blocks:
            hidden = blk(hidden) if timm_blocks else blk(
                hidden, attention_mask=None, causal_attention_mask=None)[0]
            intermediate_states.append(hidden)  # Collect state after every single ViT layer
            
        cls = hidden[:, :1, :]
        x   = hidden[:, 1:, :]

        c = c + self.gamma2 * self.attn_cnn(self.norm_c(c), ref2, x, shapes2, start2)

        if self.with_cffn:
            x = x + self.gamma_ffn * self.ffn(self.norm_ffn(x))

        return x, c, cls, intermediate_states


# ==========================================
# Encoders
# ==========================================
class PLIPFeatureExtractorAdapter(nn.Module):
    """Frozen PLIP ViT-B/32 with the CNN adapter (PACT-PLIP)."""

    def __init__(self, model_name="vinid/plip",
                 image_size=512, embed_dim=768, patch_size=32,
                 decoder_depth=3, random_encoder=False):
        super().__init__()
        self.decoder_depth = decoder_depth
        # random_encoder=True keeps PLIP's architecture with randomly initialised
        # weights (ablation: frozen random encoder). Only the vision branch is used.
        if random_encoder:
            # A random encoder has no pretrained patch embedding, so its token
            # size can differ from PLIP's native 32 px (e.g. 16 px -> 32x32 grid).
            config = CLIPConfig.from_pretrained(model_name)
            config.vision_config.patch_size = patch_size
            self.plip = CLIPModel(config)
        else:
            if patch_size != 32:
                raise ValueError("Pretrained PLIP is ViT-B/32; other patch sizes "
                                 "need random_encoder=True")
            self.plip = CLIPModel.from_pretrained(model_name)
        self.patch_size = patch_size
        self.grid_dim   = image_size // patch_size   

        old_pos_emb  = self.plip.vision_model.embeddings.position_embedding.weight
        old_grid_dim = int(math.sqrt(old_pos_emb.shape[0] - 1))
        embed_dim_pe = old_pos_emb.shape[1]

        a = old_pos_emb[1:].T.view(1, embed_dim_pe, old_grid_dim, old_grid_dim)
        b = F.interpolate(a, (self.grid_dim, self.grid_dim), mode='bicubic', align_corners=False) \
             .squeeze(0).view(embed_dim_pe, self.grid_dim * self.grid_dim).T
        new_pos_emb = torch.cat([old_pos_emb[:1], b])   

        new_layer = nn.Embedding(new_pos_emb.shape[0], embed_dim_pe)
        new_layer.weight.data = new_pos_emb
        self.plip.vision_model.embeddings.position_embedding = new_layer
        self.plip.vision_model.embeddings.position_ids = torch.arange(new_pos_emb.shape[0]).expand((1, -1))
        self.plip.vision_model.embeddings.image_size   = image_size
        self.plip.vision_model.config.image_size       = image_size

        for param in self.plip.parameters():
            param.requires_grad = False

        self.spm = SpatialPriorModule(inplanes=64, embed_dim=embed_dim)
        self.interactions = nn.ModuleList([
            InteractionBlock(dim=embed_dim, num_heads=12, n_points=4, with_cffn=True, init_values=0.1)
            for _ in range(4)
        ])

    def forward_image(self, pixel_values):
        B = pixel_values.shape[0]
        spatial_features = self.spm(pixel_values)              
        di1, di2 = deform_inputs(pixel_values, self.patch_size)

        patch_embeds = self.plip.vision_model.embeddings.patch_embedding(pixel_values).flatten(2).transpose(1, 2)         
        class_embeds = self.plip.vision_model.embeddings.class_embedding.expand(B, 1, -1)   
        hidden = torch.cat([class_embeds, patch_embeds], dim=1)
        hidden = hidden + self.plip.vision_model.embeddings.position_embedding(self.plip.vision_model.embeddings.position_ids)
        hidden = self.plip.vision_model.pre_layrnorm(hidden)

        cls_token   = hidden[:, :1, :]   
        grid_tokens = hidden[:, 1:, :]   

        layers = self.plip.vision_model.encoder.layers
        chunks = [layers[0:3], layers[3:6], layers[6:9], layers[9:12]]
        cnn_H  = pixel_values.shape[2] // 16   

        all_12_states = []
        for i, chunk in enumerate(chunks):
            grid_tokens, spatial_features, cls_token, intermediate_states = self.interactions[i](
                x=grid_tokens, c=spatial_features, cls=cls_token,
                blocks=chunk, deform_inputs1=di1, deform_inputs2=di2,
                H=cnn_H, W=cnn_H
            )
            all_12_states.extend(intermediate_states)

        # ---------------------------------------------------------
        # DYNAMIC SKIP CONNECTION SLICING
        # ---------------------------------------------------------
        # Indices are 0-11 (corresponding to layers 1-12)
        if self.decoder_depth == 1:
            extracted = [all_12_states[11]]
        elif self.decoder_depth == 3:
            extracted = [all_12_states[2], all_12_states[5], all_12_states[8]]
        elif self.decoder_depth == 6:
            extracted = [all_12_states[1], all_12_states[3], all_12_states[5], all_12_states[7], all_12_states[9], all_12_states[11]]
        elif self.decoder_depth == 9:
            extracted = [all_12_states[0], all_12_states[1], all_12_states[3], all_12_states[4], all_12_states[6], all_12_states[7], all_12_states[9], all_12_states[10], all_12_states[11]]
        elif self.decoder_depth == 12:
            extracted = all_12_states
        else:
            raise ValueError("decoder_depth must be 1, 3, 6, 9, or 12")

        return extracted


class PLIPFeatureExtractor(nn.Module):
    """Frozen PLIP ViT-B/32 without the adapter (ablation)."""

    def __init__(self, model_name="vinid/plip", extract_layers=[3, 6, 9], image_size=512, patch_size=32):
        super().__init__()
        
        self.plip = CLIPModel.from_pretrained(model_name)
        self.extract_layers = extract_layers
        self.patch_size = patch_size
        self.embed_dim = 768
        
        # --- Interpolation Logic for 512x512 ---
        old_pos_emb = self.plip.vision_model.embeddings.position_embedding.weight
        old_grid_dim = int(math.sqrt(old_pos_emb.shape[0] - 1))
        token_shape = (old_grid_dim, old_grid_dim)
        new_size = (image_size // patch_size, image_size // patch_size)
        
        # Squeeze/Stretch the embeddings
        embed_dim = old_pos_emb.shape[1] 
        a = old_pos_emb[1:].T.view(1, embed_dim, *token_shape)
        b = F.interpolate(a, new_size, mode='bicubic', align_corners=False).squeeze(0).view(embed_dim, new_size[0]*new_size[1]).T
        new_pos_emb_tensor = torch.cat([old_pos_emb[:1], b])
        
        # Overwrite model layers
        new_num_positions = new_pos_emb_tensor.shape[0]
        new_layer = nn.Embedding(new_num_positions, embed_dim)
        new_layer.weight.data = new_pos_emb_tensor
        self.plip.vision_model.embeddings.position_embedding = new_layer
        
        # Bypass HuggingFace constraints
        self.plip.vision_model.embeddings.position_ids = torch.arange(new_num_positions).expand((1, -1))
        self.plip.vision_model.embeddings.image_size = image_size
        self.plip.vision_model.config.image_size = image_size
        
        # Freeze the entire PLIP model
        for param in self.plip.parameters():
            param.requires_grad = False

    def forward_image(self, pixel_values):
        """Passes an image through the ViT and returns the specific hidden states."""
        vision_outputs = self.plip.vision_model(pixel_values=pixel_values, output_hidden_states=True)
        return [vision_outputs.hidden_states[i] for i in self.extract_layers]


class CONCHFeatureExtractorAdapter(nn.Module):
    """Frozen CONCH ViT-B/16 with the CNN adapter (PACT-CONCH)."""

    def __init__(self, image_size=512, decoder_depth=3,
                 checkpoint_path="hf_hub:MahmoodLab/conch", hf_auth_token=None):
        super().__init__()
        if image_size != 512:
            raise ValueError("The CONCH encoder expects 512x512 inputs")
        try:
            from conch.open_clip_custom import create_model_from_pretrained
        except ImportError as exc:
            raise ImportError("Install the official CONCH package: pip install git+https://github.com/Mahmoodlab/CONCH.git") from exc
        kwargs = {"checkpoint_path": checkpoint_path}
        if hf_auth_token:
            kwargs["hf_auth_token"] = hf_auth_token
        conch, _ = create_model_from_pretrained("conch_ViT-B-16", **kwargs)
        self.trunk = conch.visual.trunk
        del conch
        if len(self.trunk.blocks) != 12 or self.trunk.embed_dim != 768:
            raise ValueError("Expected CONCH ViT-B/16 with 12 blocks and width 768")
        self.patch_size = 16
        self.embed_dim = 768
        self.decoder_depth = decoder_depth
        for param in self.trunk.parameters():
            param.requires_grad = False
        self.spm = SpatialPriorModule(inplanes=64, embed_dim=768)
        self.interactions = nn.ModuleList([
            InteractionBlock(dim=768, num_heads=12, n_points=4,
                             with_cffn=True, init_values=0.1)
            for _ in range(4)
        ])

    def forward_image(self, pixel_values):
        if pixel_values.shape[-2:] != (512, 512):
            raise ValueError("CONCH expects 512x512 tiles")
        # CONCH's timm ViT uses dynamic positional interpolation for the 32x32
        # token grid. Keep its patch embedding and all 12 pretrained blocks intact.
        self.trunk.eval()
        with torch.no_grad():
            hidden = self.trunk.norm_pre(
                self.trunk.patch_drop(
                    self.trunk._pos_embed(self.trunk.patch_embed(pixel_values))))
        cls_token, grid_tokens = hidden[:, :1, :], hidden[:, 1:, :]
        spatial_features = self.spm(pixel_values)
        di1, di2 = deform_inputs(pixel_values, self.patch_size)
        all_states = []
        for i in range(4):
            grid_tokens, spatial_features, cls_token, states = self.interactions[i](
                x=grid_tokens, c=spatial_features, cls=cls_token,
                blocks=self.trunk.blocks[i * 3:(i + 1) * 3],
                deform_inputs1=di1, deform_inputs2=di2,
                H=32, W=32, timm_blocks=True)
            all_states.extend(states)
        indices = {
            1: [11], 3: [2, 5, 8], 6: [1, 3, 5, 7, 9, 11],
            9: [0, 1, 3, 4, 6, 7, 9, 10, 11],
            12: list(range(12)),
        }
        if self.decoder_depth not in indices:
            raise ValueError("decoder_depth must be 1, 3, 6, 9, or 12")
        return [all_states[i] for i in indices[self.decoder_depth]]


class CONCHFeatureExtractorNoAdapter(CONCHFeatureExtractorAdapter):
    """Frozen CONCH ViT-B/16 without the adapter (ablation)."""

    def __init__(self, image_size=512, decoder_depth=3,
                 checkpoint_path="hf_hub:MahmoodLab/conch", hf_auth_token=None):
        super().__init__(image_size=image_size, decoder_depth=decoder_depth,
                         checkpoint_path=checkpoint_path, hf_auth_token=hf_auth_token)
        del self.spm
        del self.interactions

    def forward_image(self, pixel_values):
        if pixel_values.shape[-2:] != (512, 512):
            raise ValueError("CONCH no-adapter expects 512x512 tiles")
        indices = {1: [11], 3: [2, 5, 8], 6: [1, 3, 5, 7, 9, 11],
                   9: [0, 1, 3, 4, 6, 7, 9, 10, 11], 12: list(range(12))}
        if self.decoder_depth not in indices:
            raise ValueError("decoder_depth must be 1, 3, 6, 9, or 12")
        self.trunk.eval()
        with torch.no_grad():
            hidden = self.trunk.norm_pre(
                self.trunk.patch_drop(
                    self.trunk._pos_embed(self.trunk.patch_embed(pixel_values))))
            states = []
            for index, block in enumerate(self.trunk.blocks):
                hidden = block(hidden)
                if index in indices[self.decoder_depth]:
                    states.append(hidden)
        return states


class UNIFeatureExtractor(nn.Module):
    """Frozen UNI ViT-L/16 without the adapter (ablation)."""

    def __init__(self, checkpoint_path, decoder_depth=3, image_size=512):
        super().__init__()
        if image_size != 512:
            raise ValueError("The UNI encoder expects 512x512 tiles")
        try:
            import timm
        except ImportError as exc:
            raise ImportError("UNI requires timm in the training environment") from exc
        self.encoder = timm.create_model(
            "vit_large_patch16_224", img_size=224, patch_size=16,
            init_values=1e-5, num_classes=0, dynamic_img_size=True)
        try:
            state = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        except TypeError:
            state = torch.load(checkpoint_path, map_location="cpu")
        if isinstance(state, dict) and "state_dict" in state:
            state = state["state_dict"]
        self.encoder.load_state_dict(state, strict=True)
        if len(self.encoder.blocks) != 24 or self.encoder.embed_dim != 1024:
            raise ValueError("Expected UNI ViT-L/16 (24 blocks, width 1024)")
        if decoder_depth not in (1, 3, 6, 9, 12, 24):
            raise ValueError("UNI decoder_depth must be 1, 3, 6, 9, 12, or 24")
        self.decoder_depth = decoder_depth
        self.image_size = image_size
        self.patch_size = 16
        self.embed_dim = 1024
        self.has_cls_token = True
        if decoder_depth == 1:
            self.extract_indices = [23]
        elif decoder_depth == 3:
            self.extract_indices = [7, 15, 23]
        else:
            self.extract_indices = sorted(set(
                int(round((i + 1) * 24 / decoder_depth)) - 1
                for i in range(decoder_depth)))
        self.encoder.eval()
        for parameter in self.encoder.parameters():
            parameter.requires_grad = False

    def train(self, mode=True):
        super().train(mode)
        self.encoder.eval()
        return self

    def forward_image(self, pixel_values):
        if pixel_values.shape[-2:] != (self.image_size, self.image_size):
            raise ValueError(f"UNI expects {self.image_size}x{self.image_size} inputs")
        encoder = self.encoder
        states = []
        with torch.no_grad():
            x = encoder.patch_embed(pixel_values)
            x = encoder._pos_embed(x)
            x = encoder.patch_drop(x)
            x = encoder.norm_pre(x)
            for index, block in enumerate(encoder.blocks):
                x = block(x)
                if index in self.extract_indices:
                    states.append(encoder.norm(x))
        return states


class UNIWithCNNAdapterFeatureExtractor(nn.Module):
    """Frozen UNI ViT-L/16 with the CNN adapter (PACT-UNI)."""

    def __init__(self, checkpoint_path, decoder_depth=3, image_size=512):
        super().__init__()
        if image_size != 512:
            raise ValueError("The UNI encoder expects 512x512 tiles")
        try:
            import timm
        except ImportError as exc:
            raise ImportError("UNI requires timm in the training environment") from exc
        self.trunk = timm.create_model(
            "vit_large_patch16_224", img_size=224, patch_size=16,
            init_values=1e-5, num_classes=0, dynamic_img_size=True)
        try:
            state = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        except TypeError:
            state = torch.load(checkpoint_path, map_location="cpu")
        if isinstance(state, dict) and "state_dict" in state:
            state = state["state_dict"]
        self.trunk.load_state_dict(state, strict=True)
        if len(self.trunk.blocks) != 24 or self.trunk.embed_dim != 1024:
            raise ValueError("Expected UNI ViT-L/16 (24 blocks, width 1024)")
        if decoder_depth not in (1, 3, 6, 9, 12, 24):
            raise ValueError("UNI decoder_depth must be 1, 3, 6, 9, 12, or 24")
        self.image_size = image_size
        self.decoder_depth = decoder_depth
        self.patch_size = 16
        self.embed_dim = 1024
        self.has_cls_token = True
        self.extract_indices = {
            1: [23],
            3: [7, 15, 23],
            6: [3, 7, 11, 15, 19, 23],
            9: [2, 5, 7, 10, 13, 15, 18, 21, 23],
            12: [1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23],
            24: list(range(24)),
        }[decoder_depth]
        for parameter in self.trunk.parameters():
            parameter.requires_grad = False
        self.trunk.eval()
        self.spm = SpatialPriorModule(inplanes=64, embed_dim=self.embed_dim)
        self.interactions = nn.ModuleList([
            InteractionBlock(dim=self.embed_dim, num_heads=16, n_points=4,
                             with_cffn=True, init_values=0.1)
            for _ in range(4)
        ])

    def train(self, mode=True):
        super().train(mode)
        self.trunk.eval()
        return self

    def forward_image(self, pixel_values):
        if pixel_values.shape[-2:] != (self.image_size, self.image_size):
            raise ValueError(f"UNI adapter expects {self.image_size}x{self.image_size} tiles")
        with torch.no_grad():
            hidden = self.trunk.norm_pre(
                self.trunk.patch_drop(
                    self.trunk._pos_embed(self.trunk.patch_embed(pixel_values))))
        cls_token, grid_tokens = hidden[:, :1, :], hidden[:, 1:, :]
        spatial_features = self.spm(pixel_values)
        di1, di2 = deform_inputs(pixel_values, self.patch_size)
        states = []
        for stage in range(4):
            start = stage * 6
            grid_tokens, spatial_features, cls_token, stage_states = self.interactions[stage](
                x=grid_tokens, c=spatial_features, cls=cls_token,
                blocks=self.trunk.blocks[start:start + 6],
                deform_inputs1=di1, deform_inputs2=di2,
                H=32, W=32, timm_blocks=True)
            states.extend(stage_states)
        return [states[index] for index in self.extract_indices]


# ==========================================
# Decoders
# ==========================================
class PACT(nn.Module):
    """FiLM-conditioned lightweight Transformer decoder on frozen-encoder features."""

    def __init__(self, extractor,
                 num_tasks=5,
                 vision_dim=768,
                 reduce_dim=128, reduce_cond=128,
                 complex_trans_conv=False,
                 cond_layer=0,
                 n_heads=4, patch_size=32,
                 decoder_depth=3,
                 use_film=True, num_out=2):
        # use_film=False, num_out=M+1 -> naive baseline: no one-hot / FiLM, the
        # model gets no class information and predicts M classes + background.
        super().__init__()
        self.extractor  = extractor
        self.cond_layer = cond_layer
        self.use_film = use_film
        self.num_tasks = num_tasks
        self.decoder_depth = decoder_depth
        
        # Build exactly as many reduction and norm layers as we have skip connections
        self.reduces = nn.ModuleList([
            nn.Linear(vision_dim, reduce_dim) for _ in range(self.decoder_depth)
        ])
        self.norms = nn.ModuleList([
            nn.LayerNorm(reduce_dim) for _ in range(self.decoder_depth)
        ])

        # Conditioning input is strictly the C-dimensional one-hot vector
        if use_film:
            cond_dim = num_tasks
            if reduce_cond is not None:
                self.reduce_cond = nn.Linear(cond_dim, reduce_cond)
                c_in = reduce_cond
            else:
                self.reduce_cond = None
                c_in = cond_dim

            self.film_mul = nn.Linear(c_in, reduce_dim)
            self.film_add = nn.Linear(c_in, reduce_dim)

        # Build exactly as many transformer blocks as we have skip connections
        self.blocks = nn.ModuleList([
            nn.TransformerEncoderLayer(
                d_model=reduce_dim, nhead=n_heads,
                dim_feedforward=reduce_dim * 4,
                batch_first=True, activation='relu',
                norm_first=True
            ) for _ in range(self.decoder_depth)
        ])

        if complex_trans_conv:
            self.trans_conv = nn.Sequential(
                nn.Upsample(scale_factor=patch_size, mode='bilinear', align_corners=False),
                nn.Conv2d(reduce_dim, 64, kernel_size=3, padding=1),
                nn.BatchNorm2d(64), nn.ReLU(inplace=True),
                nn.Conv2d(64, 32, kernel_size=3, padding=1),
                nn.BatchNorm2d(32), nn.ReLU(inplace=True),
                nn.Conv2d(32, 16, kernel_size=3, padding=1),
                nn.BatchNorm2d(16), nn.ReLU(inplace=True),
                nn.Conv2d(16, num_out, kernel_size=1)
            )
        else:
            self.trans_conv = nn.Sequential(
                nn.Upsample(scale_factor=patch_size, mode='bilinear', align_corners=False),
                nn.Conv2d(reduce_dim, num_out, kernel_size=3, padding=1)
            )

    def forward(self, pixel_values, task_ids, device):
        # 1. Construct orthogonal one-hot indicator: (B, num_tasks)
        if not self.use_film:
            cond = None   # naive baseline: task_ids are ignored
        elif task_ids.dim() == 1:
            cond = F.one_hot(task_ids.long(), num_classes=self.num_tasks).float().to(device)
        else:
            cond = task_ids.float().to(device)

        # 2. Image encoding through ViT-Adapter & SPM (returns 1, 3, 6, 9, or 12 states)
        activations = self.extractor.forward_image(pixel_values)
        activations = activations[::-1]  # Reverse to process deepest features first

        a = None
        for i, (activation, block, reduce_layer, norm_layer) in enumerate(
            zip(activations, self.blocks, self.reduces, self.norms)
        ):
            target_a = norm_layer(reduce_layer(activation))   

            if a is not None:
                a = target_a + a
            else:
                a = target_a

            # FiLM modulation driven by the one-hot indicator
            if self.use_film and i == self.cond_layer:
                c = self.reduce_cond(cond) if self.reduce_cond is not None else cond
                gamma = self.film_mul(c).unsqueeze(1)   
                beta  = self.film_add(c).unsqueeze(1)   
                a = gamma * a + beta

            a = block(a)   

        # Drop the CLS token before reshaping the tokens to a 2D grid.
        if getattr(self.extractor, "has_cls_token", True):
            a = a[:, 1:, :]
        B, sq, d = a.shape
        grid_dim = int(math.sqrt(sq))                             
        a        = a.view(B, grid_dim, grid_dim, d).permute(0, 3, 1, 2).contiguous()             
        return self.trans_conv(a)


class PACTCNNDecoder(nn.Module):
    """Ablation: convolutional decoder in place of the Transformer decoder.

    grid_size is the encoder token grid at 512 px input: 16 for PLIP (32 px tokens),
    32 for CONCH and UNI (16 px tokens; one upsampling stage fewer).
    """

    def __init__(self, extractor,
                 num_tasks=5,                 
                 vision_dim=768,
                 reduce_dim=128, 
                 reduce_cond=128,
                 cond_layer=0,
                 decoder_depth=3,
                 grid_size=16):
        super().__init__()
        self.extractor  = extractor
        self.cond_layer = cond_layer
        self.num_tasks = num_tasks
        self.decoder_depth = decoder_depth
        
        # 1. 1x1 Convs to reduce ViT dimensions (768 -> 128)
        self.reduces = nn.ModuleList([
            nn.Conv2d(vision_dim, reduce_dim, kernel_size=1) for _ in range(self.decoder_depth)
        ])
        
        # 2. CNN-based FiLM Modulation layers
        cond_dim = num_tasks
        if reduce_cond is not None:
            self.reduce_cond = nn.Linear(cond_dim, reduce_cond)
            c_in = reduce_cond
        else:
            self.reduce_cond = None
            c_in = cond_dim

        self.film_mul = nn.Linear(c_in, reduce_dim)
        self.film_add = nn.Linear(c_in, reduce_dim)

        # 3. Convolutional Fusion Blocks (Replaces Transformer Encoder Layers)
        # Fuses the current level with the previous level's output
        self.fusion_blocks = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(reduce_dim * 2 if i > 0 else reduce_dim, reduce_dim, kernel_size=3, padding=1),
                nn.BatchNorm2d(reduce_dim),
                nn.ReLU(inplace=True)
            ) for i in range(self.decoder_depth)
        ])

        # 4. Progressive Upsampling Head (Replaces the massive 32x Bilinear jump)
        # 16x16 -> 32x32 -> 64x64 -> 128x128 -> 256x256 -> 512x512
        self.up1 = self._up_block(reduce_dim, 64)   # 16 -> 32
        self.up2 = self._up_block(64, 32)           # 32 -> 64
        self.up3 = self._up_block(32, 16)           # 64 -> 128
        self.up4 = self._up_block(16, 16)           # 128 -> 256
        self.up5 = self._up_block(16, 16)           # 256 -> 512
        
        # Final classification map
        self.final_conv = nn.Conv2d(16, 2, kernel_size=1)
        if grid_size == 32:
            # 32 -> 64 -> 128 -> 256 -> 512: four doublings suffice.
            self.up5 = nn.Identity()
        elif grid_size != 16:
            raise ValueError("grid_size must be 16 or 32")

    def _up_block(self, in_c, out_c):
        return nn.Sequential(
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
            nn.Conv2d(in_c, out_c, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_c),
            nn.ReLU(inplace=True)
        )

    def forward(self, pixel_values, task_ids, device):
        # 1. One-Hot Conditioning
        if task_ids.dim() == 1:
            cond = F.one_hot(task_ids.long(), num_classes=self.num_tasks).float().to(device)
        else:
            cond = task_ids.float().to(device)

        # 2. Extract ViT states (e.g., layers 3, 6, 9)
        activations = self.extractor.forward_image(pixel_values)
        activations = activations[::-1]  # Deepest first

        x = None
        for i, (activation, reduce_layer, fusion_block) in enumerate(
            zip(activations, self.reduces, self.fusion_blocks)
        ):
            # A. Reshape 1D ViT tokens to 2D Spatial Grid
            # Strip CLS token: (B, 257, 768) -> (B, 256, 768)
            spatial_tokens = activation[:, 1:, :] 
            B, sq, d = spatial_tokens.shape
            grid_dim = int(math.sqrt(sq))  # 16
            
            # Reshape to (B, 768, 16, 16)
            spatial_grid = spatial_tokens.view(B, grid_dim, grid_dim, d).permute(0, 3, 1, 2).contiguous()
            
            # Reduce channels to 128
            current_feat = reduce_layer(spatial_grid)

            # B. Apply Spatial FiLM Modulation
            if i == self.cond_layer:
                c = self.reduce_cond(cond) if self.reduce_cond is not None else cond
                # Expand to (B, 128, 1, 1) to broadcast across the spatial dimensions
                gamma = self.film_mul(c).unsqueeze(2).unsqueeze(3)   
                beta  = self.film_add(c).unsqueeze(2).unsqueeze(3)   
                current_feat = (gamma * current_feat) + beta

            # C. Convolutional Fusion
            if x is not None:
                # Concatenate previous deep features with current shallow features
                fused = torch.cat([x, current_feat], dim=1)
                x = fusion_block(fused)
            else:
                x = fusion_block(current_feat)

        # 3. Progressive Upsampling (UNet-style expansion)
        x = self.up1(x)  # 32x32
        x = self.up2(x)  # 64x64
        x = self.up3(x)  # 128x128
        x = self.up4(x)  # 256x256
        x = self.up5(x)  # 512x512
        
        return self.final_conv(x)  # (B, 2, 512, 512)


# ==========================================
# Factory
# ==========================================
ENCODER_TYPES = ("adapter", "plip", "conch_no_adapter", "uni", "uni_adapter")


def normalisation(encoder_type, encoder_weights):
    """Mean/std of the encoder's pre-training (UNI: ImageNet; PLIP/CONCH: CLIP)."""
    if encoder_type in ("uni", "uni_adapter") or encoder_weights == "uni":
        return IMAGENET_MEAN, IMAGENET_STD
    return CLIP_MEAN, CLIP_STD


def build_pact(encoder_weights="plip", encoder_type="adapter", decoder_type="transformer",
               num_tasks=5, num_classes=2, decoder_depth=3, naive_multiclass=False,
               random_encoder=False, encoder_patch_size=32,
               conch_checkpoint="hf_hub:MahmoodLab/conch", encoder_checkpoint=None,
               hf_auth_token=None):
    """Build a PACT model or one of its ablations.

    encoder_weights  plip | conch | uni
    encoder_type     adapter          ViT + CNN adapter (PLIP or CONCH)
                     uni_adapter      UNI + CNN adapter (PACT-UNI)
                     plip | conch_no_adapter | uni   encoder without adapter (ablation)
    decoder_type     transformer (PACT) | cnn (ablation)
    naive_multiclass True: no class conditioning, (num_tasks + 1)-way softmax (ablation)
    random_encoder   True: PLIP architecture with frozen random weights (ablation)
    """
    if encoder_type not in ENCODER_TYPES:
        raise ValueError(f"encoder_type must be one of {ENCODER_TYPES}")
    if random_encoder and not (encoder_weights == "plip" and encoder_type == "adapter"):
        raise ValueError("random_encoder is implemented for the PLIP adapter model")
    if encoder_weights == "conch":
        if encoder_type not in ("adapter", "conch_no_adapter"):
            raise ValueError("CONCH needs encoder_type adapter or conch_no_adapter")
        cls = CONCHFeatureExtractorNoAdapter if encoder_type == "conch_no_adapter" \
            else CONCHFeatureExtractorAdapter
        extractor = cls(image_size=512, decoder_depth=decoder_depth,
                        checkpoint_path=conch_checkpoint, hf_auth_token=hf_auth_token)
    elif encoder_weights == "uni":
        if encoder_type not in ("uni", "uni_adapter"):
            raise ValueError("UNI needs encoder_type uni or uni_adapter")
        if not encoder_checkpoint:
            raise ValueError("UNI needs encoder_checkpoint (path to UNI pytorch_model.bin)")
        cls = UNIWithCNNAdapterFeatureExtractor if encoder_type == "uni_adapter" \
            else UNIFeatureExtractor
        extractor = cls(checkpoint_path=encoder_checkpoint, image_size=512,
                        decoder_depth=decoder_depth)
    elif encoder_weights == "plip":
        if encoder_type == "plip":
            extractor = PLIPFeatureExtractor(image_size=512)
        elif encoder_type == "adapter":
            extractor = PLIPFeatureExtractorAdapter(
                image_size=512, decoder_depth=decoder_depth,
                random_encoder=random_encoder, patch_size=encoder_patch_size)
        else:
            raise ValueError("PLIP needs encoder_type adapter or plip")
    else:
        raise ValueError("encoder_weights must be plip, conch or uni")

    vision_dim = getattr(extractor, "embed_dim", 768)
    if naive_multiclass:
        if decoder_type != "transformer":
            raise ValueError("naive_multiclass is implemented for the Transformer decoder")
        if num_classes != num_tasks + 1:
            raise ValueError("naive_multiclass needs num_classes = num_tasks + 1")
    elif num_classes != 2:
        raise ValueError("the class-conditioned model needs num_classes = 2")

    if decoder_type == "cnn":
        return PACTCNNDecoder(extractor=extractor, num_tasks=num_tasks, vision_dim=vision_dim,
                              reduce_dim=128, reduce_cond=128, cond_layer=0,
                              decoder_depth=decoder_depth,
                              grid_size=512 // extractor.patch_size)
    if decoder_type != "transformer":
        raise ValueError("decoder_type must be transformer or cnn")
    return PACT(extractor=extractor, num_tasks=num_tasks, vision_dim=vision_dim,
                reduce_dim=128, reduce_cond=128, complex_trans_conv=False, cond_layer=0,
                n_heads=4, patch_size=extractor.patch_size, decoder_depth=decoder_depth,
                use_film=not naive_multiclass, num_out=num_classes)


def build_pact_from_args(args):
    """build_pact from an argparse namespace / config (train and predict scripts)."""
    import os
    return build_pact(
        encoder_weights=args.encoder_weights, encoder_type=args.encoder_type,
        decoder_type=args.decoder_type, num_tasks=args.num_tasks,
        num_classes=args.num_classes, decoder_depth=args.decoder_depth,
        naive_multiclass=args.naive_multiclass, random_encoder=args.random_encoder,
        encoder_patch_size=args.encoder_patch_size, conch_checkpoint=args.conch_checkpoint,
        encoder_checkpoint=args.encoder_checkpoint, hf_auth_token=os.environ.get("HF_TOKEN"))


def add_pact_arguments(parser, cfg):
    """Model options shared by train_pact.py, predict_neptune_pact.py and predict_cmil.py."""
    from utils.helper import str2bool
    parser.add_argument("--num_classes", type=int, default=int(cfg.get("num_classes", 2)))
    parser.add_argument("--num_tasks", type=int, default=int(cfg.get("num_tasks", 5)))
    parser.add_argument("--decoder_depth", type=int, default=int(cfg.get("decoder_depth", 3)))
    parser.add_argument("--decoder_type", choices=("transformer", "cnn"),
                        default=cfg.get("decoder_type", "transformer"))
    parser.add_argument("--encoder_type", choices=ENCODER_TYPES,
                        default=cfg.get("encoder_type", "adapter"))
    parser.add_argument("--encoder_weights", choices=("plip", "conch", "uni"),
                        default=cfg.get("encoder_weights", "plip"))
    parser.add_argument("--encoder_checkpoint", type=str, default=cfg.get("encoder_checkpoint"),
                        help="UNI weights (pytorch_model.bin from MahmoodLab/UNI)")
    parser.add_argument("--conch_checkpoint", type=str,
                        default=cfg.get("conch_checkpoint", "hf_hub:MahmoodLab/conch"))
    parser.add_argument("--random_encoder", type=str2bool,
                        default=cfg.get("random_encoder", False))
    parser.add_argument("--encoder_patch_size", type=int,
                        default=int(cfg.get("encoder_patch_size", 32)))
    parser.add_argument("--naive_multiclass", type=str2bool,
                        default=cfg.get("naive_multiclass", False))

