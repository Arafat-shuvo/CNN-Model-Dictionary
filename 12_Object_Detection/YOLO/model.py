"""YOLO detector entry point. Detection models consume a list of CxHxW images."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from cnn_models import yolo_torchvision_reference


def build_model(num_classes=2, weights=None):
    return yolo_torchvision_reference()


if __name__ == "__main__":
    print("YOLO: call build_model() and pass a list of image tensors; see README for target format.")
