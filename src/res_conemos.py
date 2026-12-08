import torch
import torch.nn as nn
import torch.nn.functional as F

# -----------------------------
# FiLM (same as ConEmos)
# -----------------------------
class FiLM(nn.Module):
    def __init__(self, out_channels, cond_dim, wt_decay=1e-5):
        super(FiLM, self).__init__()
        self.out_channels = out_channels
        self.wt_decay = wt_decay
        self.fc = nn.Linear(cond_dim, 2 * out_channels)

    def forward(self, x, cond):
        z = self.fc(cond)              # [B, 2*C]
        gamma, beta = torch.chunk(z, 2, dim=1)
        gamma = gamma.view(-1, self.out_channels, 1, 1)
        beta = beta.view(-1, self.out_channels, 1, 1)
        return (1.0 + gamma) * x + beta

    def l2_regularization(self):
        return self.wt_decay * (self.fc.weight.norm()**2 + self.fc.bias.norm()**2)

# -----------------------------
# Task conditioning MLP (same as ConEmos)
# -----------------------------
class MLP(nn.Module):
    def __init__(self, in_dim, hidden_dim=64, n_layers=4):
        super(MLP, self).__init__()
        layers = []
        for i in range(n_layers):
            layers.append(nn.Linear(in_dim if i==0 else hidden_dim, hidden_dim))
            layers.append(nn.LeakyReLU(0.2, inplace=True))
        self.mlp = nn.Sequential(*layers)
        self.out_dim = hidden_dim

    def forward(self, x):
        return self.mlp(x)

# -----------------------------
# Residual Block with GroupNorm + FiLM
# -----------------------------
class ResBlockFiLM(nn.Module):
    def __init__(self, in_channels, out_channels, cond_dim, stride=1):
        super(ResBlockFiLM, self).__init__()
        self.gn1 = nn.GroupNorm(16, in_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.film1 = FiLM(out_channels, cond_dim)

        self.gn2 = nn.GroupNorm(16, out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.film2 = FiLM(out_channels, cond_dim)

        # Downsample if in/out mismatch
        self.downsample = None
        if stride != 1 or in_channels != out_channels:
            self.downsample = nn.Sequential(
                nn.GroupNorm(16, in_channels),
                nn.ReLU(inplace=True),
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False)
            )

    def forward(self, x, cond):
        residual = x
        out = self.gn1(x)
        out = self.relu(out)
        out = self.conv1(out)
        out = self.film1(out, cond)

        out = self.gn2(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.film2(out, cond)

        if self.downsample is not None:
            residual = self.downsample(x)

        return out + residual

# -----------------------------
# UNet with OmniSeg ResUNet backbone + FiLM
# -----------------------------
class ResConemos(nn.Module):
    def __init__(self, in_channels=3, out_channels=2, task_dim=6, base_features=32):
        super(ResConemos, self).__init__()
        self.mlp = MLP(task_dim)

        # Encoder (5 stages)
        self.conv1 = nn.Conv2d(in_channels, base_features, kernel_size=3, stride=1, padding=1, bias=False)
        self.enc1 = ResBlockFiLM(base_features, base_features, cond_dim=self.mlp.out_dim, stride=1)
        self.enc2 = ResBlockFiLM(base_features, base_features*2, cond_dim=self.mlp.out_dim, stride=2)
        self.enc3 = ResBlockFiLM(base_features*2, base_features*4, cond_dim=self.mlp.out_dim, stride=2)
        self.enc4 = ResBlockFiLM(base_features*4, base_features*8, cond_dim=self.mlp.out_dim, stride=2)
        self.enc5 = ResBlockFiLM(base_features*8, base_features*16, cond_dim=self.mlp.out_dim, stride=2)

        # Decoder (4 stages)
        self.up1 = nn.ConvTranspose2d(base_features*16, base_features*8, kernel_size=2, stride=2)
        self.dec1 = ResBlockFiLM(base_features*16, base_features*8, cond_dim=self.mlp.out_dim)

        self.up2 = nn.ConvTranspose2d(base_features*8, base_features*4, kernel_size=2, stride=2)
        self.dec2 = ResBlockFiLM(base_features*8, base_features*4, cond_dim=self.mlp.out_dim)

        self.up3 = nn.ConvTranspose2d(base_features*4, base_features*2, kernel_size=2, stride=2)
        self.dec3 = ResBlockFiLM(base_features*4, base_features*2, cond_dim=self.mlp.out_dim)

        self.up4 = nn.ConvTranspose2d(base_features*2, base_features, kernel_size=2, stride=2)
        self.dec4 = ResBlockFiLM(base_features*2, base_features, cond_dim=self.mlp.out_dim)

        # Final
        self.final_conv = nn.Conv2d(base_features, out_channels, kernel_size=1)
        self.final_film = FiLM(out_channels, self.mlp.out_dim)

    def forward(self, x, task_ids):
        # Task embedding
        if len(task_ids.shape) == 1:
            task_ids = task_ids.long()
        task_one_hot = F.one_hot(task_ids, num_classes=6).float()
        cond = self.mlp(task_one_hot)

        # Encoder
        x1 = self.conv1(x)
        e1 = self.enc1(x1, cond)
        e2 = self.enc2(e1, cond)
        e3 = self.enc3(e2, cond)
        e4 = self.enc4(e3, cond)
        e5 = self.enc5(e4, cond)

        # Decoder
        d1 = self.up1(e5)
        d1 = self.dec1(torch.cat([d1, e4], dim=1), cond)

        d2 = self.up2(d1)
        d2 = self.dec2(torch.cat([d2, e3], dim=1), cond)

        d3 = self.up3(d2)
        d3 = self.dec3(torch.cat([d3, e2], dim=1), cond)

        d4 = self.up4(d3)
        d4 = self.dec4(torch.cat([d4, e1], dim=1), cond)

        out = self.final_conv(d4)
        out = self.final_film(out, cond)
        return out

def UNet2D(in_channels=3):
    print("Using ResConemos")
    model = ResConemos()
    return model



# -----------------------------
# Example usage
# -----------------------------
if __name__ == "__main__":
    B, C, H, W = 2, 3, 512, 512
    x = torch.randn(B, C, H, W).cuda()
    task_ids = torch.ones(B).cuda() * 2

    model = UNet2D().cuda()
    preds = model(x, task_ids)
    print(preds.shape)  # [B, 2, H, W]

    # L2 regularization example
    reg_loss = sum(layer.l2_regularization() for layer in model.modules() if isinstance(layer, FiLM))
    print("Total FiLM L2 reg:", reg_loss.item())
