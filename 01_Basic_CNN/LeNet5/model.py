"""Folder-level entry point for LeNet5. Run scripts from the repository root."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from cnn_models import LeNet5


def build_model(num_classes=10, in_channels=1):
    return LeNet5(in_channels=in_channels, num_classes=num_classes)


if __name__ == "__main__":
    import torch
    model = build_model()
    x = torch.randn(2, 1, 32, 32)
    print("LeNet5 output:", tuple(model(x).shape))
