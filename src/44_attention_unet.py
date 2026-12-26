"""FIRECOMMANDER | Step 44. Residual U-Net with attention gates.

Same widths and depth as the Step 11 U-Net. Trained with
    python src/40_train_clean.py --seed 42 --arch resatt
"""
import importlib

import torch
from torch import nn

base = importlib.import_module("11_unet_model")


class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.layers = base.DoubleConv(in_channels, out_channels).layers[:-1]  # no final ReLU
        self.shortcut = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 1, bias=False), nn.BatchNorm2d(out_channels))

    def forward(self, x):
        return torch.relu(self.layers(x) + self.shortcut(x))


class AttentionGate(nn.Module):
    """Weight each skip-connection pixel using the decoder's coarser context."""

    def __init__(self, channels):
        super().__init__()
        self.skip = nn.Conv2d(channels, channels // 2, 1)
        self.context = nn.Conv2d(channels, channels // 2, 1)
        self.score = nn.Conv2d(channels // 2, 1, 1)

    def forward(self, skip, context):
        return skip * torch.sigmoid(self.score(torch.relu(self.skip(skip) + self.context(context))))


class ResAttUNet(base.UNet):
    def __init__(self, in_channels=12, out_channels=1):
        super().__init__(in_channels, out_channels)
        self.enc1 = ResidualBlock(in_channels, 32)
        self.enc2 = ResidualBlock(32, 64)
        self.enc3 = ResidualBlock(64, 128)
        self.bottleneck = ResidualBlock(128, 256)
        self.dec3 = ResidualBlock(256, 128)
        self.dec2 = ResidualBlock(128, 64)
        self.dec1 = ResidualBlock(64, 32)
        self.gate3, self.gate2, self.gate1 = AttentionGate(128), AttentionGate(64), AttentionGate(32)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        d = self.bottleneck(self.pool(e3))
        for up, gate, decode, skip in ((self.up3, self.gate3, self.dec3, e3),
                                       (self.up2, self.gate2, self.dec2, e2),
                                       (self.up1, self.gate1, self.dec1, e1)):
            d = up(d)
            d = decode(torch.cat([d, gate(skip, d)], dim=1))
        return self.output(d)


class ScaledUNet(base.UNet):
    """Step 11 U-Net with every channel count scaled to the given first width."""

    def __init__(self, in_channels=12, out_channels=1, width=32):
        super().__init__(in_channels, out_channels)
        w = width
        self.enc1 = base.DoubleConv(in_channels, w)
        self.enc2 = base.DoubleConv(w, 2 * w)
        self.enc3 = base.DoubleConv(2 * w, 4 * w)
        self.bottleneck = base.DoubleConv(4 * w, 8 * w)
        self.up3, self.dec3 = nn.ConvTranspose2d(8 * w, 4 * w, 2, 2), base.DoubleConv(8 * w, 4 * w)
        self.up2, self.dec2 = nn.ConvTranspose2d(4 * w, 2 * w, 2, 2), base.DoubleConv(4 * w, 2 * w)
        self.up1, self.dec1 = nn.ConvTranspose2d(2 * w, w, 2, 2), base.DoubleConv(2 * w, w)
        self.output = nn.Conv2d(w, out_channels, 1)
