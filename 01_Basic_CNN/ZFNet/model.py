"""Folder-level entry point for ZFNet. Run scripts from the repository root."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from cnn_models import ZFNet


def build_model(num_classes=1000, in_channels=3):
    return ZFNet(in_channels=in_channels, num_classes=num_classes)


if __name__ == "__main__":
    import torch
    model = build_model()
    x = torch.randn(1, 3, 224, 224)
    print("ZFNet output:", tuple(model(x).shape))
