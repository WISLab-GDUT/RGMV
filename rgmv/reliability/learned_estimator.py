"""Learned Reliability Estimator — lightweight U-Net for normal reliability.

Input:  pred_normal (3ch) + ref_image (3ch) + normal_gradient (1ch) = 7 channels
Output: R_pred ∈ [0, 1] per-pixel reliability
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch, kernel_size=3):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size, padding=kernel_size // 2),
            nn.GroupNorm(min(32, out_ch), out_ch),
            nn.ReLU(inplace=True),
        )
    def forward(self, x): return self.conv(x)


class DownBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, stride=2, padding=1),
            nn.GroupNorm(min(32, out_ch), out_ch),
            nn.ReLU(inplace=True),
        )
    def forward(self, x): return self.conv(x)


class UpBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.GroupNorm(min(32, out_ch), out_ch),
            nn.ReLU(inplace=True),
        )
    def forward(self, x): x = self.up(x); return self.conv(x)


class LearnedReliabilityEstimator(nn.Module):
    """Lightweight encoder-decoder for learned reliability estimation.

    Input channels: 7 (pred_normal R,G,B + ref_image R,G,B + gradient_mag)
    Output: (B, 1, H, W) in [0, 1]
    """
    def __init__(self, in_channels=7, base_channels=64):
        super().__init__()
        self.encoder = nn.Sequential(
            ConvBlock(in_channels, base_channels),
            ConvBlock(base_channels, base_channels),
            DownBlock(base_channels, base_channels * 2),
            DownBlock(base_channels * 2, base_channels * 4),
        )
        self.decoder = nn.Sequential(
            UpBlock(base_channels * 4, base_channels * 2),
            UpBlock(base_channels * 2, base_channels),
            nn.Conv2d(base_channels, 1, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(self, pred_normal, ref_image, gradient_mag=None):
        """pred_normal, ref_image: (B, 3, H, W) in [-1, 1]
           gradient_mag: (B, 1, H, W) optional"""
        if gradient_mag is None:
            gradient_mag = compute_normal_gradient(pred_normal)
        x = torch.cat([pred_normal, ref_image, gradient_mag], dim=1)
        feat = self.encoder(x)
        return self.decoder(feat)

    def get_trainable_param_count(self):
        return sum(p.numel() for p in self.parameters())


def compute_normal_gradient(normal, eps=1e-6):
    """Compute spatial gradient magnitude of a normal map.
    normal: (B, 3, H, W) in [-1, 1]
    Returns: (B, 1, H, W) gradient magnitude
    """
    B, C, H, W = normal.shape
    # Simple finite differences
    gx = torch.abs(normal[:, :, :, 1:] - normal[:, :, :, :-1])
    gx = F.pad(gx, (0, 1, 0, 0))
    gy = torch.abs(normal[:, :, 1:, :] - normal[:, :, :-1, :])
    gy = F.pad(gy, (0, 0, 0, 1))
    return (gx + gy).mean(dim=1, keepdim=True)  # (B, 1, H, W)
