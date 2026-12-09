"""ShuffleNetV2 PyTorch entry point (TorchVision implementation)."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cnn_models import shufflenet_v2_x1_0


def build_model(num_classes=1000, weights=None):
    return shufflenet_v2_x1_0(num_classes=num_classes, weights=weights)


if __name__ == "__main__":
    import torch
    model = build_model(num_classes=10)
    print("ShuffleNetV2 output:", tuple(model(torch.randn(1, 3, 224, 224)).shape))
