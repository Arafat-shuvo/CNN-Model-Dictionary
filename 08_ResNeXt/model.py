"""ResNeXt50_32x4d PyTorch entry point (TorchVision implementation)."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cnn_models import resnext50_32x4d


def build_model(num_classes=1000, weights=None):
    return resnext50_32x4d(num_classes=num_classes, weights=weights)


if __name__ == "__main__":
    import torch
    model = build_model(num_classes=10)
    print("ResNeXt50_32x4d output:", tuple(model(torch.randn(1, 3, 224, 224)).shape))
