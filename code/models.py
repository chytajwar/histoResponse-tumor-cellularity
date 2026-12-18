# shared model pieces: U-Net, ResNet-18 builder, device choice, seeding, tensor helpers
import random

import numpy as np
import cv2
import torch
import torch.nn as nn

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
GPU = 1  # index of the GPU to use (set to 0 if the machine has only one GPU)
if torch.cuda.is_available():
    DEVICE = torch.device(f"cuda:{GPU}" if torch.cuda.device_count() > GPU else "cuda:0")
else:
    DEVICE = torch.device("cpu")


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def image_tensor(img_rgb, size):
    # resize, scale to 0-1 and normalize with the ImageNet mean and std
    img = cv2.resize(img_rgb, (size, size), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    img = (img - MEAN) / STD
    return torch.from_numpy(img.transpose(2, 0, 1))


def mask_tensor(mask, size):
    mask = cv2.resize(mask, (size, size), interpolation=cv2.INTER_NEAREST)
    return torch.from_numpy((mask > 0).astype(np.float32))[None]


def augment(*tensors):
    # same random 90 degree rotation and horizontal flip (flip along the width) for the image and its mask
    k = random.randint(0, 3)
    flip = random.random() < 0.5
    out = []
    for t in tensors:
        t = torch.rot90(t, k, dims=(1, 2))
        if flip:
            t = torch.flip(t, dims=(2,))
        out.append(t)
    return out


# two 3x3 convolutions, each with batch norm and ReLU: one U-Net stage
class DoubleConv(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1), nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1), nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True))

    def forward(self, x):
        return self.block(x)


# U-Net: 4 encoder stages (32-256 channels), 512-channel bottleneck, decoder with skip connections; returns one logit per pixel
class UNet(nn.Module):
    def __init__(self, in_ch=3, out_ch=1, base=32):
        super().__init__()
        self.enc1 = DoubleConv(in_ch, base)
        self.enc2 = DoubleConv(base, base * 2)
        self.enc3 = DoubleConv(base * 2, base * 4)
        self.enc4 = DoubleConv(base * 4, base * 8)
        self.pool = nn.MaxPool2d(2)
        self.bottleneck = DoubleConv(base * 8, base * 16)
        self.up4 = nn.ConvTranspose2d(base * 16, base * 8, 2, stride=2)
        self.dec4 = DoubleConv(base * 16, base * 8)
        self.up3 = nn.ConvTranspose2d(base * 8, base * 4, 2, stride=2)
        self.dec3 = DoubleConv(base * 8, base * 4)
        self.up2 = nn.ConvTranspose2d(base * 4, base * 2, 2, stride=2)
        self.dec2 = DoubleConv(base * 4, base * 2)
        self.up1 = nn.ConvTranspose2d(base * 2, base, 2, stride=2)
        self.dec1 = DoubleConv(base * 2, base)
        self.out_conv = nn.Conv2d(base, out_ch, 1)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))
        b = self.bottleneck(self.pool(e4))
        d4 = self.dec4(torch.cat([self.up4(b), e4], dim=1))
        d3 = self.dec3(torch.cat([self.up3(d4), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        return self.out_conv(d1)  # logits


# soft Dice loss per patch, averaged over the batch; eps avoids division by zero for empty masks
def dice_loss(logits, target, eps=1e-6):
    p = torch.sigmoid(logits)
    inter = (p * target).sum(dim=(1, 2, 3))
    total = p.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3))
    return 1 - ((2 * inter + eps) / (total + eps)).mean()


def build_resnet(in_ch=3):
    from torchvision.models import resnet18, ResNet18_Weights
    net = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
    if in_ch == 4:
        # extra mask channel: keep the pretrained RGB weights; the 4th input channel starts as their mean
        old = net.conv1.weight.data
        net.conv1 = nn.Conv2d(4, 64, 7, stride=2, padding=3, bias=False)
        net.conv1.weight.data = torch.cat([old, old.mean(dim=1, keepdim=True)], dim=1)
    # one output between 0 and 1, since cellularity is between 0 and 1
    net.fc = nn.Sequential(nn.Linear(512, 1), nn.Sigmoid())
    return net
