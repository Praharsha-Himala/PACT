import torch
import torch.nn as nn
import torch.nn.functional as F

in_place = True

class NoBottleneck(nn.Module):
    def __init__(self, inplanes, planes, stride=1, dilation=1, downsample=None, fist_dilation=1, multi_grid=1, weight_std=False):
        super(NoBottleneck, self).__init__()
        self.weight_std = weight_std
        self.gn1 = nn.GroupNorm(16, inplanes)
        self.conv1 = nn.Conv2d(inplanes, planes, kernel_size=(3, 3), stride=stride, padding=(1,1), dilation=1, bias=False)
        self.relu = nn.ReLU(inplace=in_place)

        self.gn2 = nn.GroupNorm(16, planes)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=(3, 3), stride=1, padding=(1,1), dilation=1, bias=False)
        self.downsample = downsample
        self.dilation = dilation
        self.stride = stride

    def forward(self, x):
        residual = x

        out = self.gn1(x); out = self.relu(out); out = self.conv1(out)
        out = self.gn2(out); out = self.relu(out); out = self.conv2(out)

        if self.downsample is not None:
            residual = self.downsample(x)

        out = out + residual
        return out

class TaskHead(nn.Module):
    """
    Standard Head: [GroupNorm -> ReLU -> Conv] x 2 -> Final Projection
    """
    def __init__(self, in_channels, num_classes=2):
        super(TaskHead, self).__init__()
        # Layer 1
        self.gn1 = nn.GroupNorm(16, in_channels)
        self.relu1 = nn.ReLU(inplace=in_place)
        self.conv1 = nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False)
        
        # Layer 2
        self.gn2 = nn.GroupNorm(16, 32)
        self.relu2 = nn.ReLU(inplace=in_place)
        self.conv2 = nn.Conv2d(32, 32, kernel_size=3, padding=1, bias=False)
        
        # Layer 3 (Final Projection)
        self.conv3 = nn.Conv2d(32, num_classes, kernel_size=1)

    def forward(self, x):
        x = self.gn1(x); x = self.relu1(x); x = self.conv1(x)
        x = self.gn2(x); x = self.relu2(x); x = self.conv2(x)
        logits = self.conv3(x)
        return logits

class MultiHeadUNet(nn.Module):
    def __init__(self, layers, num_classes=2, weight_std=False):
        super(MultiHeadUNet, self).__init__()
        self.inplanes = 128
        self.weight_std = weight_std

        # --- Shared Encoder ---
        self.conv1 = nn.Conv2d(3, 32, kernel_size=(3, 3), stride=1, padding=(1,1), bias=False)
        self.layer0 = self._make_layer(NoBottleneck, 32, 32, layers[0], stride=(1, 1))
        self.layer1 = self._make_layer(NoBottleneck, 32, 64, layers[1], stride=(2, 2))
        self.layer2 = self._make_layer(NoBottleneck, 64, 128, layers[2], stride=(2, 2))
        self.layer3 = self._make_layer(NoBottleneck, 128, 256, layers[3], stride=(2, 2))
        self.layer4 = self._make_layer(NoBottleneck, 256, 256, layers[4], stride=(2, 2))

        self.fusionConv = nn.Sequential(
            nn.GroupNorm(16, 256),
            nn.ReLU(inplace=in_place),
            nn.Conv2d(256, 256, kernel_size=(1, 1), stride=1, padding=(0,0), bias=False)
        )

        # --- Shared Decoder ---
        self.upsamplex2 = nn.Upsample(scale_factor=(2, 2))
        self.x8_resb = self._make_layer(NoBottleneck, 256, 128, 1, stride=(1, 1))
        self.x4_resb = self._make_layer(NoBottleneck, 128, 64, 1, stride=(1, 1))
        self.x2_resb = self._make_layer(NoBottleneck, 64, 32, 1, stride=(1, 1))
        self.x1_resb = self._make_layer(NoBottleneck, 32, 32, 1, stride=(1, 1))

        # --- 5 Separate Heads ---
        self.heads = nn.ModuleList([
            TaskHead(in_channels=32, num_classes=num_classes) for _ in range(5)
        ])

    def _make_layer(self, block, inplanes, planes, blocks, stride=(1, 1), dilation=1, multi_grid=1):
        downsample = None
        if stride[0] != 1 or stride[1] != 1 or inplanes != planes:
            downsample = nn.Sequential(
                nn.GroupNorm(16, inplanes),
                nn.ReLU(inplace=in_place),
                nn.Conv2d(inplanes, planes, kernel_size=(1, 1), stride=stride, padding=(0, 0), dilation=1, bias=False)
            )

        layers = []
        layers.append(block(inplanes, planes, stride, dilation=dilation, downsample=downsample, weight_std=self.weight_std))
        for i in range(1, blocks):
            layers.append(block(planes, planes, dilation=dilation, weight_std=self.weight_std))

        return nn.Sequential(*layers)

    def encoding_task(self, task_id):
        N = task_id.shape[0]
        task_encoding = torch.zeros(size=(N, 5))   #### change the channel
        for i in range(N):
            task_encoding[i, task_id[i].long()]=1
        return task_encoding.cuda()

    def extract_features(self, input):
        # Encoder
        x = self.conv1(input)
        x = self.layer0(x); skip0 = x
        x = self.layer1(x); skip1 = x
        x = self.layer2(x); skip2 = x
        x = self.layer3(x); skip3 = x
        x = self.layer4(x)
        x = self.fusionConv(x)

        # Decoder
        x = self.upsamplex2(x); x = x + skip3; x = self.x8_resb(x)
        x = self.upsamplex2(x); x = x + skip2; x = self.x4_resb(x)
        x = self.upsamplex2(x); x = x + skip1; x = self.x2_resb(x)
        x = self.upsamplex2(x); x = x + skip0; x = self.x1_resb(x)
        return x

    def forward(self, input, task_id=None):
        features = self.extract_features(input)

        if task_id is not None:
            # --- TRAINING ---
            # 1. We call encoding_task as requested (to maintain the flow you expect)
            encoded = self.encoding_task(task_id)
            
            # 2. Extract the integer index from the encoded vector or raw input 
            # (Here we use the raw input for speed, but it corresponds to the encoding)
            current_task = int(task_id[0].item())
            
            # 3. Select the specific head
            return self.heads[current_task](features)
        
        else:
            # --- TESTING (task_id=None) ---
            all_outputs = []
            for head in self.heads:
                all_outputs.append(head(features))
            return all_outputs

def UNet2D(num_classes=2, weight_std=False):
    print(f"Initializing Multi-Head UNet for {num_classes} classes")
    model = MultiHeadUNet([1, 2, 2, 2, 2], num_classes, weight_std)
    return model

if __name__ == '__main__':
    # --- DUMMY CHECK ---
    print("Checking MultiHeadUNet...")
    model = UNet2D(num_classes=2)
    model.eval()
    
    x = torch.randn(2, 3, 256, 256)
    t_id = torch.tensor([1.0, 1.0]) # Task 1
    
    # 1. Train Mode
    out = model(x, t_id)
    print(f"Train Output (Task 1): {out.shape}") # Expected: [2, 2, 256, 256]
    
    # 2. Test Mode
    out_all = model(x, task_id=None)
    print(f"Test Output Heads: {len(out_all)}") # Expected: 5