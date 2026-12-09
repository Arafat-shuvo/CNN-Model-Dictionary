"""deeplabv3_resnet50 segmentation model entry point; TorchVision expects RGB input."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from cnn_models import deeplabv3_resnet50

def build_model(num_classes=2, weights=None):
    return deeplabv3_resnet50(num_classes=num_classes, weights=weights)

if __name__ == "__main__":
    import torch
    model = build_model()
    output = model(torch.randn(1, 3, 224, 224))["out"]
    print("deeplabv3_resnet50 output:", tuple(output.shape))
