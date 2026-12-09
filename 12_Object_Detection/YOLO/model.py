"""YOLO detector entry point using the optional Ultralytics PyTorch package."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from cnn_models import yolo_model

def build_model(weights="yolo11n.pt", task="detect"):
    # Install optional dependency: pip install ultralytics
    return yolo_model(weights=weights, task=task)

if __name__ == "__main__":
    print("Install ultralytics, then call build_model(weights='path/to/weights.pt').")
