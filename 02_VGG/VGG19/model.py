"""Folder-level entry point for VGG19. Run scripts from the repository root."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from cnn_models import VGG19


def build_model(num_classes=1000, weights=None):
    return VGG19(num_classes=num_classes)


if __name__ == "__main__":
    import torch
    model = build_model(num_classes=10)
    x = torch.randn(1, 3, 224, 224)
    y = model(x)
    if isinstance(y, dict): y = y.get("out", y)
    print("VGG19 output:", tuple(y.shape))
