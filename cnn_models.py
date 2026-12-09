"""PyTorch reference implementations for CNN-Model-Dictionary.

Run commands from the repository root. Classification models return logits.
Segmentation models return logits with shape (B, classes, H, W) or
(B, classes, D, H, W). Detection factories return torchvision detectors.
"""
from __future__ import annotations

from typing import Optional, Sequence
import torch
from torch import nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Basic CNNs
# ---------------------------------------------------------------------------
class LeNet5(nn.Module):
    def __init__(self, in_channels: int = 1, num_classes: int = 10):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 6, 5), nn.Tanh(), nn.AvgPool2d(2),
            nn.Conv2d(6, 16, 5), nn.Tanh(), nn.AvgPool2d(2),
            nn.Conv2d(16, 120, 5), nn.Tanh(),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Linear(120, 84), nn.Tanh(),
            nn.Linear(84, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


class AlexNet(nn.Module):
    def __init__(self, in_channels: int = 3, num_classes: int = 1000,
                 dropout: float = 0.5):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 64, 11, stride=4, padding=2), nn.ReLU(True),
            nn.MaxPool2d(3, stride=2),
            nn.Conv2d(64, 192, 5, padding=2), nn.ReLU(True),
            nn.MaxPool2d(3, stride=2),
            nn.Conv2d(192, 384, 3, padding=1), nn.ReLU(True),
            nn.Conv2d(384, 256, 3, padding=1), nn.ReLU(True),
            nn.Conv2d(256, 256, 3, padding=1), nn.ReLU(True),
            nn.MaxPool2d(3, stride=2),
            nn.AdaptiveAvgPool2d((6, 6)),
        )
        self.classifier = nn.Sequential(
            nn.Dropout(dropout), nn.Linear(256 * 6 * 6, 4096), nn.ReLU(True),
            nn.Dropout(dropout), nn.Linear(4096, 4096), nn.ReLU(True),
            nn.Linear(4096, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


class ZFNet(nn.Module):
    """ZFNet-style classifier; first layer uses 7x7/2 rather than AlexNet 11x11/4."""
    def __init__(self, in_channels: int = 3, num_classes: int = 1000):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 96, 7, stride=2, padding=1), nn.ReLU(True),
            nn.MaxPool2d(3, stride=2, padding=1),
            nn.Conv2d(96, 256, 5, padding=2), nn.ReLU(True),
            nn.MaxPool2d(3, stride=2, padding=1),
            nn.Conv2d(256, 384, 3, padding=1), nn.ReLU(True),
            nn.Conv2d(384, 384, 3, padding=1), nn.ReLU(True),
            nn.Conv2d(384, 256, 3, padding=1), nn.ReLU(True),
            nn.MaxPool2d(3, stride=2, padding=1),
            nn.AdaptiveAvgPool2d((6, 6)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Linear(256 * 6 * 6, 4096), nn.ReLU(True),
            nn.Dropout(0.5), nn.Linear(4096, 4096), nn.ReLU(True),
            nn.Dropout(0.5), nn.Linear(4096, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


# ---------------------------------------------------------------------------
# VGG family
# ---------------------------------------------------------------------------
_VGG_CONFIGS = {
    11: [64, "M", 128, "M", 256, 256, "M", 512, 512, "M", 512, 512, "M"],
    16: [64, 64, "M", 128, 128, "M", 256, 256, 256, "M",
         512, 512, 512, "M", 512, 512, 512, "M"],
    19: [64, 64, "M", 128, 128, "M", 256, 256, 256, 256, "M",
         512, 512, 512, 512, "M", 512, 512, 512, 512, "M"],
}


class VGG(nn.Module):
    def __init__(self, depth: int = 16, in_channels: int = 3,
                 num_classes: int = 1000, batch_norm: bool = False):
        super().__init__()
        if depth not in _VGG_CONFIGS:
            raise ValueError("depth must be 11, 16 or 19")
        layers = []
        channels = in_channels
        for item in _VGG_CONFIGS[depth]:
            if item == "M":
                layers.append(nn.MaxPool2d(2, 2))
            else:
                layers.append(nn.Conv2d(channels, item, 3, padding=1))
                if batch_norm:
                    layers.append(nn.BatchNorm2d(item))
                layers.append(nn.ReLU(inplace=True))
                channels = item
        self.features = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool2d((7, 7))
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Linear(512 * 7 * 7, 4096), nn.ReLU(True),
            nn.Dropout(0.5), nn.Linear(4096, 4096), nn.ReLU(True),
            nn.Dropout(0.5), nn.Linear(4096, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.pool(self.features(x)))


class VGG11(VGG):
    def __init__(self, in_channels=3, num_classes=1000, batch_norm=False):
        super().__init__(11, in_channels, num_classes, batch_norm)


class VGG16(VGG):
    def __init__(self, in_channels=3, num_classes=1000, batch_norm=False):
        super().__init__(16, in_channels, num_classes, batch_norm)


class VGG19(VGG):
    def __init__(self, in_channels=3, num_classes=1000, batch_norm=False):
        super().__init__(19, in_channels, num_classes, batch_norm)


# ---------------------------------------------------------------------------
# TorchVision classification backbones
# ---------------------------------------------------------------------------
def _tv_classifier(name: str, num_classes: int, weights=None, **kwargs):
    """Create a TorchVision classification model and replace its classifier."""
    from torchvision import models
    if not hasattr(models, name):
        raise ValueError(f"TorchVision does not provide model {name}")
    model = getattr(models, name)(weights=weights, **kwargs)
    if hasattr(model, "fc") and isinstance(model.fc, nn.Linear):
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    elif hasattr(model, "classifier"):
        classifier = model.classifier
        if isinstance(classifier, nn.Linear):
            model.classifier = nn.Linear(classifier.in_features, num_classes)
        elif isinstance(classifier, nn.Sequential):
            for i in range(len(classifier) - 1, -1, -1):
                if isinstance(classifier[i], nn.Linear):
                    classifier[i] = nn.Linear(classifier[i].in_features, num_classes)
                    break
                if isinstance(classifier[i], nn.Conv2d):
                    classifier[i] = nn.Conv2d(classifier[i].in_channels, num_classes, 1)
                    break
    return model


def resnet18(num_classes=1000, weights=None):
    return _tv_classifier("resnet18", num_classes, weights)


def resnet34(num_classes=1000, weights=None):
    return _tv_classifier("resnet34", num_classes, weights)


def resnet50(num_classes=1000, weights=None):
    return _tv_classifier("resnet50", num_classes, weights)


def resnet101(num_classes=1000, weights=None):
    return _tv_classifier("resnet101", num_classes, weights)


def inception_v3(num_classes=1000, weights=None, aux_logits=False):
    from torchvision import models
    model = models.inception_v3(weights=weights, aux_logits=aux_logits)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    if model.AuxLogits is not None:
        model.AuxLogits.fc = nn.Linear(model.AuxLogits.fc.in_features, num_classes)
    return model


def densenet121(num_classes=1000, weights=None):
    return _tv_classifier("densenet121", num_classes, weights)


def efficientnet_b0(num_classes=1000, weights=None):
    return _tv_classifier("efficientnet_b0", num_classes, weights)


def mobilenet_v2(num_classes=1000, weights=None):
    return _tv_classifier("mobilenet_v2", num_classes, weights)


def mobilenet_v3_small(num_classes=1000, weights=None):
    return _tv_classifier("mobilenet_v3_small", num_classes, weights)


def resnext50_32x4d(num_classes=1000, weights=None):
    return _tv_classifier("resnext50_32x4d", num_classes, weights)


def convnext_tiny(num_classes=1000, weights=None):
    return _tv_classifier("convnext_tiny", num_classes, weights)


def shufflenet_v2_x1_0(num_classes=1000, weights=None):
    return _tv_classifier("shufflenet_v2_x1_0", num_classes, weights)


# ---------------------------------------------------------------------------
# Segmentation building blocks and U-Net variants
# ---------------------------------------------------------------------------
class ConvBlock2D(nn.Module):
    def __init__(self, in_ch, out_ch, norm=True):
        super().__init__()
        layers = [nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=not norm)]
        if norm: layers.append(nn.BatchNorm2d(out_ch))
        layers += [nn.ReLU(inplace=True),
                   nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=not norm)]
        if norm: layers.append(nn.BatchNorm2d(out_ch))
        layers.append(nn.ReLU(inplace=True))
        self.block = nn.Sequential(*layers)

    def forward(self, x): return self.block(x)


class UpFuse2D(nn.Module):
    def __init__(self, in_ch, skip_ch, out_ch):
        super().__init__()
        self.conv = ConvBlock2D(in_ch + skip_ch, out_ch)

    def forward(self, x, skip):
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.conv(torch.cat([skip, x], dim=1))


class UNet(nn.Module):
    def __init__(self, in_channels=1, num_classes=2, base_channels=32):
        super().__init__()
        c = base_channels
        self.enc1 = ConvBlock2D(in_channels, c)
        self.enc2 = ConvBlock2D(c, c*2)
        self.enc3 = ConvBlock2D(c*2, c*4)
        self.enc4 = ConvBlock2D(c*4, c*8)
        self.pool = nn.MaxPool2d(2)
        self.bridge = ConvBlock2D(c*8, c*16)
        self.up4 = UpFuse2D(c*16, c*8, c*8)
        self.up3 = UpFuse2D(c*8, c*4, c*4)
        self.up2 = UpFuse2D(c*4, c*2, c*2)
        self.up1 = UpFuse2D(c*2, c, c)
        self.head = nn.Conv2d(c, num_classes, 1)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))
        b = self.bridge(self.pool(e4))
        d4 = self.up4(b, e4)
        d3 = self.up3(d4, e3)
        d2 = self.up2(d3, e2)
        d1 = self.up1(d2, e1)
        return self.head(d1)


class AttentionGate2D(nn.Module):
    def __init__(self, skip_ch, gate_ch, inter_ch):
        super().__init__()
        self.theta = nn.Conv2d(skip_ch, inter_ch, 1, bias=False)
        self.phi = nn.Conv2d(gate_ch, inter_ch, 1, bias=False)
        self.psi = nn.Sequential(nn.ReLU(inplace=True), nn.Conv2d(inter_ch, 1, 1), nn.Sigmoid())

    def forward(self, skip, gate):
        gate = F.interpolate(gate, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        alpha = self.psi(self.theta(skip) + self.phi(gate))
        return skip * alpha


class AttentionUNet(UNet):
    def __init__(self, in_channels=1, num_classes=2, base_channels=32):
        super().__init__(in_channels, num_classes, base_channels)
        c = base_channels
        self.att4 = AttentionGate2D(c*8, c*16, c*4)
        self.att3 = AttentionGate2D(c*4, c*8, c*2)
        self.att2 = AttentionGate2D(c*2, c*4, c)
        self.att1 = AttentionGate2D(c, c*2, max(1, c//2))

    def forward(self, x):
        e1 = self.enc1(x); e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2)); e4 = self.enc4(self.pool(e3))
        b = self.bridge(self.pool(e4))
        d4 = self.up4(b, self.att4(e4, b))
        d3 = self.up3(d4, self.att3(e3, d4))
        d2 = self.up2(d3, self.att2(e2, d3))
        d1 = self.up1(d2, self.att1(e1, d2))
        return self.head(d1)


class ResidualBlock2D(nn.Module):
    def __init__(self, in_ch, out_ch, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.shortcut = (nn.Identity() if in_ch == out_ch and stride == 1 else
                         nn.Sequential(nn.Conv2d(in_ch, out_ch, 1, stride, bias=False),
                                       nn.BatchNorm2d(out_ch)))

    def forward(self, x):
        return F.relu(self.bn2(self.conv2(F.relu(self.bn1(self.conv1(x))))) +
                      self.shortcut(x), inplace=True)


class ResUNet(nn.Module):
    def __init__(self, in_channels=1, num_classes=2, base_channels=32):
        super().__init__()
        c = base_channels
        self.e1 = ResidualBlock2D(in_channels, c)
        self.e2 = ResidualBlock2D(c, c*2, 2)
        self.e3 = ResidualBlock2D(c*2, c*4, 2)
        self.e4 = ResidualBlock2D(c*4, c*8, 2)
        self.bridge = ResidualBlock2D(c*8, c*16, 2)
        self.d4 = UpFuse2D(c*16, c*8, c*8)
        self.d3 = UpFuse2D(c*8, c*4, c*4)
        self.d2 = UpFuse2D(c*4, c*2, c*2)
        self.d1 = UpFuse2D(c*2, c, c)
        self.head = nn.Conv2d(c, num_classes, 1)

    def forward(self, x):
        e1=self.e1(x); e2=self.e2(e1); e3=self.e3(e2); e4=self.e4(e3)
        b=self.bridge(e4)
        return self.head(self.d1(self.d2(self.d3(self.d4(b,e4),e3),e2),e1))


class UNetPlusPlus(UNet):
    """Compact nested-skip U-Net++ with a single final prediction head."""
    def __init__(self, in_channels=1, num_classes=2, base_channels=32):
        super().__init__(in_channels, num_classes, base_channels)
        c=base_channels
        self.x0_1=ConvBlock2D(c+c, c)
        self.x1_1=ConvBlock2D(c*2+c*2, c*2)
        self.x2_1=ConvBlock2D(c*4+c*4, c*4)
        self.x0_2=ConvBlock2D(c*4, c)
        self.x1_2=ConvBlock2D(c*4+c*4, c*2)
        self.x0_3=ConvBlock2D(c*5, c)

    def forward(self,x):
        x0_0=self.enc1(x); x1_0=self.enc2(self.pool(x0_0))
        x2_0=self.enc3(self.pool(x1_0)); x3_0=self.enc4(self.pool(x2_0))
        x4_0=self.bridge(self.pool(x3_0))
        x3_1=self.up4(x4_0,x3_0)
        x2_1=self.x2_1(torch.cat([x2_0,F.interpolate(x3_1,size=x2_0.shape[-2:],mode="bilinear",align_corners=False)],1))
        x1_1=self.x1_1(torch.cat([x1_0,F.interpolate(x2_1,size=x1_0.shape[-2:],mode="bilinear",align_corners=False)],1))
        x0_1=self.x0_1(torch.cat([x0_0,F.interpolate(x1_1,size=x0_0.shape[-2:],mode="bilinear",align_corners=False)],1))
        x1_2=self.x1_2(torch.cat([x1_0,x1_1,F.interpolate(x2_1,size=x1_0.shape[-2:],mode="bilinear",align_corners=False)],1))
        x0_2=self.x0_2(torch.cat([x0_0,x0_1,F.interpolate(x1_2,size=x0_0.shape[-2:],mode="bilinear",align_corners=False)],1))
        x0_3=self.x0_3(torch.cat([x0_0,x0_1,x0_2,F.interpolate(x1_2,size=x0_0.shape[-2:],mode="bilinear",align_corners=False)],1))
        return self.head(x0_3)


# ---------------------------------------------------------------------------
# TorchVision segmentation and object detection models
# ---------------------------------------------------------------------------
def deeplabv3_resnet50(num_classes=21, weights=None):
    from torchvision.models.segmentation import deeplabv3_resnet50 as build
    model = build(weights=weights, weights_backbone=None)
    model.classifier[-1] = nn.Conv2d(256, num_classes, 1)
    return model


def fcn_resnet50(num_classes=21, weights=None):
    from torchvision.models.segmentation import fcn_resnet50 as build
    model = build(weights=weights, weights_backbone=None)
    model.classifier[-1] = nn.Conv2d(512, num_classes, 1)
    return model


def faster_rcnn_resnet50_fpn(num_classes=2, weights=None):
    from torchvision.models.detection import fasterrcnn_resnet50_fpn as build
    from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
    model = build(weights=weights, weights_backbone=None)
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
    return model


def ssd300_vgg16(num_classes=2, weights=None):
    from torchvision.models.detection import ssd300_vgg16 as build
    model = build(weights=weights, weights_backbone=None, num_classes=num_classes)
    return model


def yolo_model(weights="yolo11n.pt", task="detect"):
    """Load a specific Ultralytics YOLO checkpoint (optional dependency).

    Install with: pip install ultralytics. Pass a local checkpoint path for
    reproducible/offline runs after obtaining the checkpoint separately.
    """
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise ImportError("Install the optional dependency with: pip install ultralytics") from exc
    return YOLO(weights, task=task)

# ---------------------------------------------------------------------------
# 3D medical segmentation: 3D U-Net and V-Net
# ---------------------------------------------------------------------------
class ConvBlock3D(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv3d(in_ch,out_ch,3,padding=1,bias=False), nn.InstanceNorm3d(out_ch, affine=True),
            nn.LeakyReLU(0.1,inplace=True),
            nn.Conv3d(out_ch,out_ch,3,padding=1,bias=False), nn.InstanceNorm3d(out_ch, affine=True),
            nn.LeakyReLU(0.1,inplace=True),
        )
    def forward(self,x): return self.block(x)


class UNet3D(nn.Module):
    def __init__(self,in_channels=1,num_classes=2,base_channels=16):
        super().__init__(); c=base_channels
        self.e1=ConvBlock3D(in_channels,c); self.e2=ConvBlock3D(c,c*2)
        self.e3=ConvBlock3D(c*2,c*4); self.e4=ConvBlock3D(c*4,c*8)
        self.pool=nn.MaxPool3d(2); self.bridge=ConvBlock3D(c*8,c*16)
        self.d4=ConvBlock3D(c*16+c*8,c*8); self.d3=ConvBlock3D(c*8+c*4,c*4)
        self.d2=ConvBlock3D(c*4+c*2,c*2); self.d1=ConvBlock3D(c*2+c,c)
        self.head=nn.Conv3d(c,num_classes,1)
    def _up(self,x,skip):
        return F.interpolate(x,size=skip.shape[-3:],mode="trilinear",align_corners=False)
    def forward(self,x):
        e1=self.e1(x); e2=self.e2(self.pool(e1)); e3=self.e3(self.pool(e2))
        e4=self.e4(self.pool(e3)); b=self.bridge(self.pool(e4))
        d4=self.d4(torch.cat([e4,self._up(b,e4)],1))
        d3=self.d3(torch.cat([e3,self._up(d4,e3)],1))
        d2=self.d2(torch.cat([e2,self._up(d3,e2)],1))
        d1=self.d1(torch.cat([e1,self._up(d2,e1)],1))
        return self.head(d1)


class VNetResidual3D(nn.Module):
    def __init__(self,in_ch,out_ch):
        super().__init__()
        self.conv1=nn.Conv3d(in_ch,out_ch,3,padding=1,bias=False)
        self.norm1=nn.BatchNorm3d(out_ch)
        self.conv2=nn.Conv3d(out_ch,out_ch,3,padding=1,bias=False)
        self.norm2=nn.BatchNorm3d(out_ch)
        self.skip=nn.Identity() if in_ch==out_ch else nn.Conv3d(in_ch,out_ch,1)
    def forward(self,x):
        y=F.leaky_relu(self.norm1(self.conv1(x)),0.1,inplace=True)
        y=self.norm2(self.conv2(y))
        return F.leaky_relu(y+self.skip(x),0.1,inplace=True)


class VNet(nn.Module):
    def __init__(self,in_channels=1,num_classes=2,base_channels=16):
        super().__init__(); c=base_channels
        self.e1=VNetResidual3D(in_channels,c); self.e2=VNetResidual3D(c,c*2)
        self.e3=VNetResidual3D(c*2,c*4); self.e4=VNetResidual3D(c*4,c*8)
        self.pool=nn.MaxPool3d(2); self.bridge=VNetResidual3D(c*8,c*16)
        self.d4=VNetResidual3D(c*16+c*8,c*8); self.d3=VNetResidual3D(c*8+c*4,c*4)
        self.d2=VNetResidual3D(c*4+c*2,c*2); self.d1=VNetResidual3D(c*2+c,c)
        self.head=nn.Conv3d(c,num_classes,1)
    def up(self,x,s): return F.interpolate(x,size=s.shape[-3:],mode="trilinear",align_corners=False)
    def forward(self,x):
        e1=self.e1(x); e2=self.e2(self.pool(e1)); e3=self.e3(self.pool(e2))
        e4=self.e4(self.pool(e3)); b=self.bridge(self.pool(e4))
        d4=self.d4(torch.cat([e4,self.up(b,e4)],1))
        d3=self.d3(torch.cat([e3,self.up(d4,e3)],1))
        d2=self.d2(torch.cat([e2,self.up(d3,e2)],1))
        d1=self.d1(torch.cat([e1,self.up(d2,e1)],1))
        return self.head(d1)


class DenseLayer2D(nn.Module):
    def __init__(self,in_ch,growth=16):
        super().__init__()
        self.net=nn.Sequential(nn.BatchNorm2d(in_ch),nn.ReLU(inplace=True),
                               nn.Conv2d(in_ch,growth,3,padding=1,bias=False))
    def forward(self,x): return torch.cat([x,self.net(x)],1)


class DenseBlock2D(nn.Module):
    def __init__(self,in_ch,layers=4,growth=16):
        super().__init__()
        self.layers=nn.ModuleList([DenseLayer2D(in_ch+i*growth,growth) for i in range(layers)])
        self.out_channels=in_ch+layers*growth
    def forward(self,x):
        for layer in self.layers: x=layer(x)
        return x


class DenseUNet(nn.Module):
    def __init__(self,in_channels=1,num_classes=2,base_channels=32,growth=16):
        super().__init__(); c=base_channels
        self.e1=DenseBlock2D(in_channels,3,growth); c1=in_channels+3*growth
        self.t1=nn.Conv2d(c1,c,1); self.e2=DenseBlock2D(c,3,growth); c2=c+3*growth
        self.t2=nn.Conv2d(c2,c*2,1); self.e3=DenseBlock2D(c*2,3,growth); c3=c*2+3*growth
        self.t3=nn.Conv2d(c3,c*4,1); self.bridge=DenseBlock2D(c*4,3,growth); cb=c*4+3*growth
        self.d3=ConvBlock2D(cb+c*4,c*4); self.d2=ConvBlock2D(c*4+c*2,c*2)
        self.d1=ConvBlock2D(c*2+c,c); self.head=nn.Conv2d(c,num_classes,1)
        self.pool=nn.MaxPool2d(2)
    def up(self,x,s): return F.interpolate(x,size=s.shape[-2:],mode="bilinear",align_corners=False)
    def forward(self,x):
        e1=self.t1(self.e1(x)); e2=self.t2(self.e2(self.pool(e1)))
        e3=self.t3(self.e3(self.pool(e2))); b=self.bridge(self.pool(e3))
        d3=self.d3(torch.cat([e3,self.up(b,e3)],1))
        d2=self.d2(torch.cat([e2,self.up(d3,e2)],1))
        d1=self.d1(torch.cat([e1,self.up(d2,e1)],1))
        return self.head(d1)


class NNUNetBaseline(UNet):
    """Configurable U-Net baseline, not a full nnU-Net auto-configuration pipeline."""
    def __init__(self, in_channels=1, num_classes=2, base_channels=32):
        super().__init__(in_channels, num_classes, base_channels)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    # Lightweight shape smoke tests; run: python cnn_models.py
    tests = [
        (LeNet5(), torch.randn(2, 1, 32, 32)),
        (AlexNet(num_classes=5), torch.randn(1, 3, 224, 224)),
        (VGG11(num_classes=5), torch.randn(1, 3, 224, 224)),
        (UNet(in_channels=1, num_classes=3, base_channels=8), torch.randn(1, 1, 128, 128)),
        (UNet3D(in_channels=1, num_classes=3, base_channels=4), torch.randn(1, 1, 32, 64, 64)),
    ]
    for model, sample in tests:
        with torch.no_grad():
            output = model(sample)
        if isinstance(output, dict):
            print(type(model).__name__, {k: tuple(v.shape) for k, v in output.items()})
        else:
            print(type(model).__name__, tuple(output.shape), f"{count_parameters(model):,} params")
