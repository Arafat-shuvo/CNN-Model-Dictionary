# CNN Model Dictionary

A structured, PyTorch-based reference collection of Convolutional Neural Network (CNN) architectures for image classification, object detection, image segmentation, and medical image analysis.

## Goals
- Explain CNN architectures in a consistent, beginner-friendly format.
- Provide readable PyTorch implementations and shape examples.
- Compare model families, strengths, limitations, and common use cases.
- Support reproducible experiments without bundling large datasets or pretrained weights.

## Repository map

```text
CNN-Model-Dictionary/
├── models/
│   ├── classification.py   # LeNet-5, AlexNet, VGG-style, ResNet blocks
│   └── unet.py              # 2D U-Net for semantic segmentation
├── examples/
│   └── train_cifar10.py     # Minimal classification training example
├── tests/
│   └── test_shapes.py       # Output-shape smoke tests
├── docs/
│   └── MODEL_INDEX.md       # Architecture index and learning roadmap
├── requirements.txt
└── README.md
```

## Included architectures

| Family | Models / components | Main task |
|---|---|---|
| Early CNNs | LeNet-5, AlexNet | Image classification |
| VGG | VGG-style network (11/13/16/19 configurations) | Image classification |
| Residual networks | Residual BasicBlock and Bottleneck building blocks | Deep image classification |
| Segmentation | U-Net (2D) | Semantic and medical image segmentation |

The repository will grow to cover ResNet variants, GoogLeNet/Inception, DenseNet, MobileNet, EfficientNet, ConvNeXt, detection models, and medical-imaging architectures.

## Installation

Python 3.10+ is recommended.

```bash
git clone https://github.com/Arafat-shuvo/CNN-Model-Dictionary.git
cd CNN-Model-Dictionary
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

For a CUDA-enabled PyTorch build, install the version matching your NVIDIA driver and CUDA environment from the official PyTorch installation selector before installing the remaining requirements.

## Quick examples

```python
import torch
from models.classification import LeNet5, AlexNet, VGG

x = torch.randn(4, 1, 32, 32)
print(LeNet5(num_classes=10)(x).shape)

x = torch.randn(4, 3, 224, 224)
print(AlexNet(num_classes=10)(x).shape)
print(VGG("VGG16", num_classes=10)(x).shape)
```

U-Net example:

```python
from models.unet import UNet
import torch

model = UNet(in_channels=4, out_channels=3)
images = torch.randn(2, 4, 256, 256)
logits = model(images)
print(logits.shape)  # (2, 3, 256, 256)
```

## Run tests

```bash
pytest -q
```

## Run the CIFAR-10 example

```bash
python examples/train_cifar10.py --epochs 5 --batch-size 128
```

The example downloads CIFAR-10 through TorchVision. It is a demonstration, not a benchmark. Results depend on hardware, random seed, and training configuration.

## Design conventions
- Models return raw logits; apply softmax only when probabilities are needed for inference.
- Segmentation models return logits with shape `(N, classes, H, W)`.
- Input dimensions and channel counts are documented per architecture.
- Pretrained weights are not silently downloaded.
- Dataset-specific preprocessing and train/validation/test splits should be documented in each experiment.

## Roadmap
See [docs/MODEL_INDEX.md](docs/MODEL_INDEX.md) for the planned model catalogue.

## Disclaimer
Implementations are educational reference code. Validate architecture details, preprocessing, metrics, and data splits before using models in research or clinical workflows.

## License
MIT License. See [LICENSE](LICENSE).
