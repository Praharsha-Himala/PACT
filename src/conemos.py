import torch
import torch.nn as nn
import torch.nn.functional as F

# -----------------------------
# FiLM Layer with manual L2 regularization
# -----------------------------
class FiLM(nn.Module):
    def __init__(self, out_channels, cond_dim, wt_decay=1e-5):
        super(FiLM, self).__init__()
        self.out_channels = out_channels
        self.wt_decay = wt_decay
        # Single linear layer producing gamma and beta concatenated
        self.fc = nn.Linear(cond_dim, 2 * out_channels)

    def forward(self, x, cond):
        """
        x    : [B, C, H, W] feature map
        cond : [B, cond_dim] conditioning vector
        """
        z = self.fc(cond)              # [B, 2*C]
        gamma, beta = torch.chunk(z, 2, dim=1)  # each [B, C]

        # Reshape for broadcasting
        gamma = gamma.view(-1, self.out_channels, 1, 1)
        beta = beta.view(-1, self.out_channels, 1, 1)

        # FiLM modulation
        out = (1.0 + gamma) * x + beta
        return out

    def l2_regularization(self):
        """Return L2 regularization term for this layer"""
        return self.wt_decay * (self.fc.weight.norm()**2 + self.fc.bias.norm()**2)

# -----------------------------
# Conv Block with optional FiLM
# -----------------------------
class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels, cond_dim=None):
        super(ConvBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu1 = nn.ReLU(inplace=True)
        self.film1 = FiLM(out_channels, cond_dim) if cond_dim is not None else None

        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.relu2 = nn.ReLU(inplace=True)
        self.film2 = FiLM(out_channels, cond_dim) if cond_dim is not None else None

    def forward(self, x, cond=None):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu1(x)
        if self.film1 is not None:
            x = self.film1(x, cond)

        x = self.conv2(x)
        x = self.bn2(x)
        x = self.relu2(x)
        if self.film2 is not None:
            x = self.film2(x, cond)
        return x

# -----------------------------
# MLP for task conditioning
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
# Conemos-style UNet
# -----------------------------
class Conemos(nn.Module):
    def __init__(self, in_channels=3, out_channels=2, task_dim=6, base_features=32):
        super(Conemos, self).__init__()
        self.mlp = MLP(task_dim)

        # Encoder
        self.enc1 = ConvBlock(in_channels, base_features, cond_dim=self.mlp.out_dim)
        self.enc2 = ConvBlock(base_features, base_features*2, cond_dim=self.mlp.out_dim)
        self.enc3 = ConvBlock(base_features*2, base_features*4, cond_dim=self.mlp.out_dim)
        self.enc4 = ConvBlock(base_features*4, base_features*8, cond_dim=self.mlp.out_dim)

        self.pool = nn.MaxPool2d(2)

        # Decoder
        self.up1 = nn.ConvTranspose2d(base_features*8, base_features*4, kernel_size=2, stride=2)
        self.dec1 = ConvBlock(base_features*8, base_features*4, cond_dim=self.mlp.out_dim)

        self.up2 = nn.ConvTranspose2d(base_features*4, base_features*2, kernel_size=2, stride=2)
        self.dec2 = ConvBlock(base_features*4, base_features*2, cond_dim=self.mlp.out_dim)

        self.up3 = nn.ConvTranspose2d(base_features*2, base_features, kernel_size=2, stride=2)
        self.dec3 = ConvBlock(base_features*2, base_features, cond_dim=self.mlp.out_dim)

        # Final conv + FiLM
        self.final_conv = nn.Conv2d(base_features, out_channels, kernel_size=1)
        self.final_film = FiLM(out_channels, self.mlp.out_dim)

    def forward(self, x, task_ids):
        # task_ids: [B] or [B,1], e.g., torch.ones(B)*2
        if len(task_ids.shape)==1:
            task_ids = task_ids.long()
        task_one_hot = F.one_hot(task_ids, num_classes=6).float()
        cond = self.mlp(task_one_hot)

        # Encoder
        e1 = self.enc1(x, cond)
        p1 = self.pool(e1)

        e2 = self.enc2(p1, cond)
        p2 = self.pool(e2)

        e3 = self.enc3(p2, cond)
        p3 = self.pool(e3)

        e4 = self.enc4(p3, cond)

        # Decoder
        d1 = self.up1(e4)
        d1 = self.dec1(torch.cat([d1, e3], dim=1), cond)

        d2 = self.up2(d1)
        d2 = self.dec2(torch.cat([d2, e2], dim=1), cond)

        d3 = self.up3(d2)
        d3 = self.dec3(torch.cat([d3, e1], dim=1), cond)

        out = self.final_conv(d3)
        out = self.final_film(out, cond)  # logits, no sigmoid
        return out


def UNet2D():
    print("Using Conemos")
    model = Conemos(in_channels=3)
    return model
# -----------------------------
# Example usage
# -----------------------------
if __name__ == "__main__":
    B, C, H, W = 4, 3, 512, 512
    x = torch.randn(B, C, H, W).cuda()
    task_ids = torch.ones(B).cuda() * 2

    model = Conemos().cuda()
    preds = model(x, task_ids)
    print(preds.shape)  # [B, 2, H, W]

    # L2 regularization example
    reg_loss = sum(layer.l2_regularization() for layer in model.modules() if isinstance(layer, FiLM))
    print("Total FiLM L2 reg:", reg_loss.item())
