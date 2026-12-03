"""Final single-head SpeedyCell. No downloads or pretrained construction side effects."""

import math
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import resnext50_32x4d
from ._convnext import ConvNeXt


class Conv(nn.Sequential):
    def __init__(self, a, b):
        super().__init__(
            nn.Conv2d(a, b, 3, padding=1, bias=False),
            nn.BatchNorm2d(b),
            nn.ReLU(inplace=True),
        )


class Block(nn.Module):
    def __init__(self, a, s, b):
        super().__init__()
        self.conv1 = Conv(a + s, b)
        self.conv2 = Conv(b, b)

    def forward(self, x, skip=None):
        x = F.interpolate(x, scale_factor=2, mode="nearest")
        if skip is not None:
            x = torch.cat([x, skip], 1)
        return self.conv2(self.conv1(x))


def gaussian(raw):
    r = raw.permute(0, 2, 3, 1).reshape(raw.shape[0], -1, 5)
    L = r.new_zeros((*r.shape[:-1], 2, 2))
    L[..., 0, 0] = F.softplus(r[..., 2]) + 0.001
    L[..., 1, 0] = r[..., 3]
    L[..., 1, 1] = F.softplus(r[..., 4]) + 0.001
    return dict(
        offset=1.5 * r[..., :2].tanh(), chol=L, covariance=L @ L.transpose(-1, -2)
    )


class Heads(nn.Module):
    def __init__(self, layout):
        super().__init__()
        self.layout = layout
        self.fusion = nn.Sequential(nn.Conv2d(80, 32, 1), nn.ReLU())
        if layout == "sequential":
            self.corr = nn.Sequential(
                nn.Conv2d(32, 32, 3, padding=1), nn.ReLU(), nn.Conv2d(32, 1, 1)
            )
            self.loc = nn.Sequential(
                nn.Conv2d(32, 32, 3, padding=1), nn.ReLU(), nn.Conv2d(32, 5, 1)
            )
        elif layout == "named":
            self.correspondence_tower = nn.Sequential(
                nn.Conv2d(32, 32, 3, padding=1), nn.ReLU()
            )
            self.localization_tower = nn.Sequential(
                nn.Conv2d(32, 32, 3, padding=1), nn.ReLU()
            )
            self.correspondence = nn.Conv2d(32, 1, 1)
            self.location = nn.Conv2d(32, 5, 1)
        else:
            raise ValueError("Unknown checkpoint head layout")
        corr = self.corr[-1] if layout == "sequential" else self.correspondence
        loc = self.loc[-1] if layout == "sequential" else self.location
        nn.init.constant_(corr.bias, -5)
        nn.init.zeros_(loc.weight)
        nn.init.zeros_(loc.bias)
        with torch.no_grad():
            loc.bias[2] = loc.bias[4] = math.log(math.expm1(1 - 0.001))

    def forward(self, mid, full):
        f = self.fusion(torch.cat([mid, F.avg_pool2d(full, 4)], 1))
        c = (
            self.corr(f)
            if self.layout == "sequential"
            else self.correspondence(self.correspondence_tower(f))
        )
        l = (
            self.loc(f)
            if self.layout == "sequential"
            else self.location(self.localization_tower(f))
        )
        return dict(logit=c.flatten(1), **gaussian(l))


class SpeedyCell(nn.Module):
    def __init__(self, encoder="resnext50_32x4d", classes=(1, 2), head_layout="named"):
        super().__init__()
        self.classes = list(classes)
        self.encoder_name = encoder
        if encoder == "resnext50_32x4d":
            self.encoder = resnext50_32x4d(weights=None)
            del self.encoder.fc
            del self.encoder.avgpool
        elif encoder == "convnext_base":
            self.encoder = ConvNeXt(depths=[3, 3, 27, 3], dims=[128, 256, 512, 1024])
            del self.encoder.head
            del self.encoder.norm
            self.adapters = nn.ModuleList(
                [
                    nn.Conv2d(a, b, 1)
                    for a, b in [(128, 256), (256, 512), (512, 1024), (1024, 2048)]
                ]
            )
            self.shallow_adapter = nn.Conv2d(128, 64, 1)
        else:
            raise ValueError("Unsupported encoder")
        self.decoder = nn.ModuleList(
            [
                Block(a, s, b)
                for a, s, b in [
                    (2048, 1024, 256),
                    (256, 512, 128),
                    (128, 256, 64),
                    (64, 64, 32),
                    (32, 0, 16),
                ]
            ]
        )
        self.heads = Heads(head_layout)
        self.classifier = nn.Sequential(
            nn.Linear(32, 64), nn.ReLU(), nn.Linear(64, len(classes))
        )
        self.register_buffer(
            "mean", torch.tensor([0.485, 0.456, 0.406])[None, :, None, None]
        )
        self.register_buffer(
            "std", torch.tensor([0.229, 0.224, 0.225])[None, :, None, None]
        )

    def encode_features(self, image):
        x = (image - self.mean) / self.std
        e = self.encoder
        if self.encoder_name == "resnext50_32x4d":
            z0 = e.relu(e.bn1(e.conv1(x)))
            z1 = e.layer1(e.maxpool(z0))
            z2 = e.layer2(z1)
            z3 = e.layer3(z2)
            z4 = e.layer4(z3)
            return z0, z1, z2, z3, z4
        features = []
        for down, stage in zip(e.downsample_layers, e.stages):
            x = stage(down(x))
            features.append(x)
        return (
            F.interpolate(
                self.shallow_adapter(features[0]),
                scale_factor=2,
                mode="bilinear",
                align_corners=False,
            ),
            *[a(f) for a, f in zip(self.adapters, features)],
        )

    def forward(self, x):
        if x.ndim != 4 or x.shape[1] != 3 or x.shape[-1] % 32 or x.shape[-2] % 32:
            raise ValueError("RGB input dimensions must be multiples of32")
        z0, z1, z2, z3, d = self.encode_features(x)
        for i, (block, skip) in enumerate(zip(self.decoder, [z3, z2, z1, z0, None])):
            d = block(d, skip)
            if i == 2:
                mid = d
        o = self.heads(mid, d)
        o["local_features"] = d
        return o

    def classify(self, o, points, batch=0):
        f = o["local_features"][batch].permute(1, 2, 0)
        h, w = f.shape[:2]
        x = points[:, 0].clamp(0, w - 1)
        y = points[:, 1].clamp(0, h - 1)
        x0 = x.floor().long()
        y0 = y.floor().long()
        x1 = (x0 + 1).clamp_max(w - 1)
        y1 = (y0 + 1).clamp_max(h - 1)
        a = (x - x0)[:, None]
        b = (y - y0)[:, None]
        z = (
            (1 - a) * (1 - b) * f[y0, x0]
            + a * (1 - b) * f[y0, x1]
            + (1 - a) * b * f[y1, x0]
            + a * b * f[y1, x1]
        )
        return self.classifier(torch.cat([z, z], -1))
