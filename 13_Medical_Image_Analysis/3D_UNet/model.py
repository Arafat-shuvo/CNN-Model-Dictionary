"""UNet3D medical segmentation model entry point."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from cnn_models import UNet3D


def build_model(in_channels=1, num_classes=2, base_channels=16):
    return UNet3D(in_channels=in_channels, num_classes=num_classes, base_channels=base_channels)


if __name__ == "__main__":
    import torch
    model = build_model()
    sample = torch.randn(1, 1, 32, 64, 64) if True else torch.randn(1, 1, 128, 128)
    print("UNet3D output:", tuple(model(sample).shape))
