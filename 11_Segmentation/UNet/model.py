"""UNet semantic-segmentation model entry point."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from cnn_models import UNet


def build_model(in_channels=1, num_classes=2):
    return UNet(in_channels=in_channels, num_classes=num_classes) if "UNet" in {"UNet","UNetPlusPlus","AttentionUNet","ResUNet"} else UNet(num_classes=num_classes)


if __name__ == "__main__":
    import torch
    model = build_model()
    output = model(torch.randn(1, 1, 128, 128))
    if isinstance(output, dict): output = output["out"]
    print("UNet output:", tuple(output.shape))
