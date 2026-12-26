"""SmallResNet18: the selected classifier of Milestone 2 (step 1, Daniel).

Copied unchanged from notebooks/m2_optimizers.ipynb so that step 5 trains exactly the
same architecture: a 3x3 stem (32 channels, stride 1), four stages of two residual
blocks (32, 64, 128, 256 channels; stride 2 at stages 2-4), global average pooling
and a linear layer to 10 logits. 2,797,610 parameters with dropout 0.
"""
import torch.nn as nn
import torch.nn.functional as F


class ResidualBlock(nn.Module):
    def __init__(self, in_ch, out_ch, stride=1, dropout=0.0):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.drop = nn.Dropout2d(dropout) if dropout > 0 else nn.Identity()
        self.skip = (nn.Sequential(nn.Conv2d(in_ch, out_ch, 1, stride=stride, bias=False), nn.BatchNorm2d(out_ch))
                     if (stride != 1 or in_ch != out_ch) else nn.Identity())

    def forward(self, x):
        out = self.drop(F.relu(self.bn1(self.conv1(x)), inplace=True))
        return F.relu(self.bn2(self.conv2(out)) + self.skip(x), inplace=True)


class SmallResNet18(nn.Module):
    def __init__(self, num_classes=10, dropout=0.0):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(3, 32, 3, 1, 1, bias=False), nn.BatchNorm2d(32), nn.ReLU(inplace=True))
        self.stage1 = nn.Sequential(ResidualBlock(32, 32, 1, dropout), ResidualBlock(32, 32, 1, dropout))
        self.stage2 = nn.Sequential(ResidualBlock(32, 64, 2, dropout), ResidualBlock(64, 64, 1, dropout))
        self.stage3 = nn.Sequential(ResidualBlock(64, 128, 2, dropout), ResidualBlock(128, 128, 1, dropout))
        self.stage4 = nn.Sequential(ResidualBlock(128, 256, 2, dropout), ResidualBlock(256, 256, 1, dropout))
        self.gap = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(256, num_classes)

    def forward(self, x):
        x = self.stage4(self.stage3(self.stage2(self.stage1(self.stem(x)))))
        return self.fc(self.gap(x).flatten(1))
