"""Folder-level entry point for ResNet50. Run scripts from the repository root."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from cnn_models import resnet50


def build_model(num_classes=1000, weights=None):
    return resnet50(num_classes=num_classes, weights=weights)


if __name__ == "__main__":
    import torch
    model = build_model(num_classes=10)
    x = torch.randn(1, 3, 224, 224)
    y = model(x)
    if isinstance(y, dict): y = y.get("out", y)
    print("ResNet50 output:", tuple(y.shape))
