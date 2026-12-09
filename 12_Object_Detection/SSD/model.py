"""SSD300 detector entry point. Detection models consume a list of CxHxW images."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from cnn_models import ssd300_vgg16


def build_model(num_classes=2, weights=None):
    return ssd300_vgg16(num_classes=num_classes, weights=weights)


if __name__ == "__main__":
    print("SSD300: call build_model() and pass a list of image tensors; see README for target format.")
