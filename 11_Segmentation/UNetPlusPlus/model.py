"""UNetPlusPlus semantic-segmentation model entry point."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from cnn_models import UNetPlusPlus


def build_model(in_channels=1, num_classes=2):
    return UNetPlusPlus(in_channels=in_channels, num_classes=num_classes) if "UNetPlusPlus" in {"UNet","UNetPlusPlus","AttentionUNet","ResUNet"} else UNetPlusPlus(num_classes=num_classes)


if __name__ == "__main__":
    import torch
    model = build_model()
    output = model(torch.randn(1, 1, 128, 128))
    if isinstance(output, dict): output = output["out"]
    print("UNetPlusPlus output:", tuple(output.shape))
