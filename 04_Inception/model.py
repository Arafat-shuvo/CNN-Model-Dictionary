"""InceptionV3 PyTorch entry point (TorchVision implementation)."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cnn_models import inception_v3


def build_model(num_classes=1000, weights=None):
    return inception_v3(num_classes=num_classes, weights=weights)


if __name__ == "__main__":
    import torch
    model = build_model(num_classes=10)
    print("InceptionV3 output:", tuple(model(torch.randn(1, 3, 224, 224)).shape))
