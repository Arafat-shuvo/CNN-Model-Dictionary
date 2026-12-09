<div align="center">

<img src="assets/a79039df-3363-452f-a3f2-3ab8980d8b0d.webp"
     alt="CNN Model Dictionary Banner"
     width="100%">

</div>


# CNN Model Dictionary

A structured learning and research repository for understanding, implementing, and experimenting with **Convolutional Neural Network (CNN) architectures** using Python and PyTorch.

This repository organizes CNN models by architecture family and computer-vision task. It covers foundational classification networks, modern CNN backbones, semantic segmentation, object detection, and medical image analysis.

> **Project status:** The directory structure and model documentation placeholders are in place. Implementations, training scripts, evaluation pipelines, and reproducible experiment results will be added progressively. A folder's presence does not mean its model implementation is complete or benchmarked.

---

## Objectives

- Build a well-organized dictionary of important CNN architectures.
- Explain each architecture's core idea, structure, advantages, limitations, and applications.
- Implement models in clear, reusable PyTorch code.
- Provide training and evaluation examples with documented configurations.
- Compare architectures using fair, reproducible experiments.
- Support learning, computer-vision projects, and medical-imaging research.

## Repository Structure

```text
CNN-Model-Dictionary/
│
├── README.md
├── requirements.txt
├── LICENSE
├── .gitignore
│
├── 01_Basic_CNN/
│   ├── LeNet5/
│   ├── AlexNet/
│   └── ZFNet/
│
├── 02_VGG/
│   ├── VGG11/
│   ├── VGG16/
│   └── VGG19/
│
├── 03_ResNet/
│   ├── ResNet18/
│   ├── ResNet34/
│   ├── ResNet50/
│   └── ResNet101/
│
├── 04_Inception/
├── 05_DenseNet/
├── 06_EfficientNet/
├── 07_MobileNet/
├── 08_ResNeXt/
├── 09_ConvNeXt/
├── 10_ShuffleNet/
│
├── 11_Segmentation/
│   ├── UNet/
│   ├── UNetPlusPlus/
│   ├── AttentionUNet/
│   ├── ResUNet/
│   ├── DeepLabV3/
│   └── FCN/
│
├── 12_Object_Detection/
│   ├── YOLO/
│   ├── SSD/
│   └── FasterRCNN/
│
└── 13_Medical_Image_Analysis/
    ├── 2D_UNet/
    ├── 3D_UNet/
    ├── VNet/
    ├── nnUNet/
    └── DenseUNet/
```

Each model directory is intended to contain, where applicable:

| File | Purpose |
|---|---|
| `README.md` | Architecture explanation, key concepts, input/output shapes, references, and usage |
| `model.py` | PyTorch model implementation |
| `train.py` | Training pipeline |
| `test.py` | Evaluation or inference example |
| `config.yaml` | Experiment configuration, when useful |

The exact files may differ depending on the architecture.

## Architecture Catalogue

### 1. Basic CNNs
- **LeNet-5** — an early convolutional network designed for handwritten-digit recognition.
- **AlexNet** — a landmark deep CNN that helped establish modern large-scale image classification.
- **ZFNet** — an improved AlexNet-style architecture that helped investigate CNN feature representations.

### 2. VGG
- **VGG11, VGG16, VGG19** — networks built from repeated small convolution filters and pooling operations.

### 3. ResNet
- **ResNet18, ResNet34, ResNet50, ResNet101** — residual networks that use shortcut connections to support deeper architectures.

### 4. Modern CNN Families
- **Inception** — multi-branch convolution modules.
- **DenseNet** — dense connections between feature layers.
- **EfficientNet** — compound scaling of network depth, width, and resolution.
- **MobileNet** — efficient networks designed for resource-constrained devices.
- **ResNeXt** — grouped transformations and cardinality.
- **ConvNeXt** — a modernized CNN design.
- **ShuffleNet** — efficient channel operations for lightweight networks.

### 5. Image Segmentation
- **U-Net** — encoder-decoder architecture with skip connections.
- **U-Net++** — nested skip pathways for feature fusion.
- **Attention U-Net** — attention gates to emphasize relevant features.
- **ResUNet** — residual learning integrated with U-Net.
- **DeepLabV3** — atrous convolution and multi-scale context.
- **FCN** — fully convolutional networks for dense prediction.

### 6. Object Detection
- **YOLO** — one-stage object detection family.
- **SSD** — single-shot multibox detection.
- **Faster R-CNN** — region-proposal-based object detection.

### 7. Medical Image Analysis
- **2D U-Net** — slice-based medical image segmentation.
- **3D U-Net** — volumetric segmentation using 3D operations.
- **V-Net** — volumetric segmentation architecture.
- **nnU-Net** — self-configuring biomedical image segmentation framework.
- **DenseUNet** — dense connectivity for segmentation feature reuse.

---

## Architecture Comparison Table

The table below provides a high-level comparison of the architectures in this repository. It focuses on their design principles and typical trade-offs rather than claiming benchmark results. Actual performance depends on the dataset, implementation, input resolution, training protocol, and hardware.

| Family | Architecture | Core design | Main advantage | Main trade-off | Typical use |
|---|---|---|---|---|---|
| Basic CNN | LeNet-5 | Compact convolution and pooling stages | Simple and easy to understand | Limited representational capacity for complex images | Digit recognition and CNN fundamentals |
| Basic CNN | AlexNet | Deep CNN with ReLU, pooling, and regularization | Landmark large-scale image-classification design | Large parameter count compared with newer efficient models | Image classification and historical study |
| Basic CNN | ZFNet | AlexNet-style network with tuned filters and strides | Improved feature-map resolution and interpretability | Retains many limitations of early CNN designs | CNN visualization and classification study |
| VGG | VGG11 | Repeated 3×3 convolutions with a comparatively shallow configuration | Straightforward architecture | Dense parameter usage, especially in classifier layers | Baseline classification and feature extraction |
| VGG | VGG16 | Deeper stack of small 3×3 convolutions | Strong, systematic feature hierarchy | High memory and computation cost | Classification and transfer learning |
| VGG | VGG19 | Deeper VGG configuration | Additional representational depth | More computation without guaranteed improvement | Feature extraction and architecture comparison |
| Residual | ResNet18 | Basic residual blocks | Lightweight residual baseline | Less representational depth than larger variants | Classification and compact feature backbones |
| Residual | ResNet34 | Deeper basic residual blocks | More depth while retaining a simple block design | Higher compute than ResNet18 | General-purpose classification |
| Residual | ResNet50 | Bottleneck residual blocks | Good depth/capacity balance | More complex and computationally demanding than ResNet18/34 | Classification and transfer learning |
| Residual | ResNet101 | Deeper bottleneck residual network | High representational capacity | Higher training and inference cost | Large-scale recognition and feature extraction |
| Multi-branch | Inception | Parallel convolution branches with multi-scale feature processing | Captures features at multiple receptive-field scales | More complex branch structure and implementation | Image classification and multi-scale features |
| Dense connectivity | DenseNet | Each layer receives features from preceding layers | Feature reuse and strong gradient flow | Feature concatenation can increase memory use | Classification and dense prediction backbones |
| Efficient CNN | EfficientNet | Compound scaling of depth, width, and input resolution | Systematic accuracy/efficiency scaling | Scaling and resolution choices need careful configuration | Classification under compute constraints |
| Efficient CNN | MobileNet | Depthwise-separable convolution | Low parameter and computation footprint | Accuracy can be sensitive to model width and input resolution | Mobile and edge inference |
| Grouped convolution | ResNeXt | Split-transform-merge with grouped convolutions (cardinality) | Expands transformation diversity efficiently | Grouped operations may be hardware-dependent | High-capacity visual recognition |
| Modern CNN | ConvNeXt | Modernized convolutional stages inspired by contemporary design practices | Strong CNN baseline with updated design choices | Larger configurations may be costly | Modern classification and backbone research |
| Efficient CNN | ShuffleNet | Pointwise group convolution and channel shuffle | Efficient channel mixing for small devices | Compact models may have limited capacity | Mobile and embedded vision |
| Segmentation | FCN | Fully convolutional prediction with upsampling | Foundational end-to-end dense prediction approach | Coarse localization may limit boundary precision | Semantic segmentation baselines |
| Segmentation | U-Net | Encoder-decoder with skip connections | Combines context with spatial detail | Memory use can grow with image size and channel width | Biomedical and general image segmentation |
| Segmentation | U-Net++ | Nested and redesigned skip pathways | Richer multi-scale feature fusion | More complex and potentially heavier than U-Net | Fine-grained segmentation research |
| Segmentation | Attention U-Net | Attention gates on skip connections | Can emphasize task-relevant spatial features | Additional modules do not guarantee better results | Medical image segmentation |
| Segmentation | ResUNet | Residual blocks within an encoder-decoder | Residual learning with multi-scale localization | More design choices than a plain U-Net | Segmentation of complex structures |
| Segmentation | DeepLabV3 | Atrous convolution and multi-scale context (ASPP) | Captures context at multiple effective receptive fields | Atrous operations and output-stride choices affect cost and detail | Natural-scene semantic segmentation |
| Object detection | YOLO | One-stage, grid/dense prediction family | Designed for fast end-to-end detection | Speed/accuracy trade-offs vary substantially by version and size | Real-time object detection |
| Object detection | SSD | One-stage detection over multiple feature scales | Multi-scale predictions in a single pass | Small-object performance can depend on feature-map resolution | Real-time detection and embedded applications |
| Object detection | Faster R-CNN | Two-stage detector with a region proposal network | Strong region-based localization framework | Typically more complex and slower than lightweight one-stage detectors | Accuracy-focused object detection |
| Medical imaging | 2D U-Net | U-Net applied to individual image slices | Lower memory requirement than full-volume 3D processing | May lose through-plane spatial context | Slice-based CT/MRI segmentation |
| Medical imaging | 3D U-Net | 3D convolutions over volumetric patches | Learns volumetric context | High GPU memory and compute requirements | 3D medical volume segmentation |
| Medical imaging | V-Net | 3D residual encoder-decoder with volumetric convolutions | Designed for volumetric segmentation | 3D computation can be expensive | Volumetric medical image segmentation |
| Medical imaging | DenseUNet | Dense connectivity integrated into U-Net-style segmentation | Reuses features across layers and scales | Concatenation may increase memory consumption | Medical image segmentation |
| Medical imaging | nnU-Net | Self-configuring segmentation pipeline and training framework | Adapts preprocessing, configuration, and training to the dataset | It is a framework/pipeline, not just one fixed network architecture | Strong biomedical segmentation baselines |

### Quick selection guide

| Requirement | Architectures to consider | Why |
|---|---|---|
| Learn CNN fundamentals | LeNet-5, AlexNet, VGG | Clear progression from basic to deeper convolutional designs |
| Establish a general classification baseline | ResNet18, ResNet50, ConvNeXt | Widely useful residual and modern CNN design families |
| Explore feature reuse | DenseNet, DenseUNet | Dense connectivity encourages reuse of intermediate features |
| Target mobile or edge devices | MobileNet, ShuffleNet, EfficientNet | Designed with computational efficiency in mind |
| Study multi-scale feature extraction | Inception, DeepLabV3, SSD | Use parallel branches, atrous context, or multi-scale prediction |
| Build a semantic segmentation baseline | FCN, U-Net, DeepLabV3 | Foundational dense-prediction approaches with different design goals |
| Study U-Net variants | U-Net++, Attention U-Net, ResUNet | Explore nested fusion, attention gates, and residual learning |
| Detect objects in images | YOLO, SSD, Faster R-CNN | Compare one-stage and two-stage detection approaches |
| Segment medical volumes | 3D U-Net, V-Net, nnU-Net | Designed or configured for volumetric biomedical data |
| Work with limited GPU memory | 2D U-Net, ResNet18, MobileNet | 2D or compact configurations can reduce resource requirements; validate for the task |

**Important:** This is a qualitative architecture guide, not a leaderboard. Do not infer that one model is universally more accurate or faster than another from this table. For a fair empirical comparison, use the same dataset split, preprocessing, input size, training budget, evaluation metrics, and hardware, and report parameter count, FLOPs, latency, and memory where relevant.

---

## PyTorch Implementations

The repository now includes PyTorch model code for the architecture catalogue.

### Code organization

| File | Purpose |
|---|---|
| `cnn_models.py` | Central model definitions and TorchVision model factories |
| `<model-folder>/model.py` | Small folder-level entry point for that architecture |
| `training.py` | Reusable classification, segmentation and TorchVision detection training loops |
| `metrics.py` | Classification accuracy, multiclass Dice and IoU metrics |

Run commands from the repository root so the folder-level `model.py` files can import `cnn_models.py`.

### Install and test a model

```bash
pip install -r requirements.txt
python cnn_models.py
```

Example — LeNet-5:

```python
import torch
from cnn_models import LeNet5

model = LeNet5(in_channels=1, num_classes=10)
images = torch.randn(8, 1, 32, 32)
logits = model(images)
print(logits.shape)  # [8, 10]
```

Example — ResNet-50:

```python
from cnn_models import resnet50

model = resnet50(num_classes=5, weights=None)
```

Example — U-Net for multi-class segmentation:

```python
import torch
from cnn_models import UNet

model = UNet(in_channels=4, num_classes=4, base_channels=32)
images = torch.randn(2, 4, 256, 256)
pixel_logits = model(images)  # [2, 4, 256, 256]
```

Example — 3D U-Net:

```python
import torch
from cnn_models import UNet3D

model = UNet3D(in_channels=4, num_classes=4, base_channels=8)
volumes = torch.randn(1, 4, 32, 128, 128)
voxel_logits = model(volumes)  # [1, 4, 32, 128, 128]
```

### Training examples

Create your own `Dataset` and `DataLoader` for the dataset and annotation format. Then use the shared training functions:

```python
import torch
from torch.utils.data import DataLoader
from cnn_models import resnet18
from training import train_classifier

device = "cuda" if torch.cuda.is_available() else "cpu"
model = resnet18(num_classes=5)
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)

# train_loader must yield (images, integer_class_labels).
history = train_classifier(
    model=model,
    train_loader=train_loader,
    val_loader=val_loader,
    optimizer=optimizer,
    device=device,
    epochs=20,
)
```

For segmentation, use `train_segmenter(...)`; for TorchVision detectors, use `train_torchvision_detector(...)`. The expected batch formats are documented in `training.py`.

### Architecture-specific notes

- **TorchVision backbones:** Inception, DenseNet, EfficientNet, MobileNet, ResNeXt, ConvNeXt, ShuffleNet, ResNet, DeepLabV3, FCN, SSD and Faster R-CNN use official TorchVision implementations/factories where applicable. Set `weights=None` for random initialization; choose a compatible TorchVision weights enum when using pretrained weights.
- **YOLO:** YOLO is a family of model generations, not a single fixed network. The optional `yolo_model()` loader uses the Ultralytics PyTorch package. Install it separately with `pip install ultralytics` and specify the exact checkpoint/version used in an experiment.
- **nnU-Net:** `NNUNetBaseline` is a configurable U-Net baseline for experimentation. It is **not** the complete self-configuring nnU-Net framework. For a true nnU-Net pipeline, use the official nnU-Net project and follow its dataset/planning workflow.
- **DenseUNet:** The included `DenseUNet` is a 2D dense-block U-Net reference variant. It is not a reproduction of every paper-specific DenseUNet/H-DenseUNet design; match the exact paper and dimensionality before claiming equivalence.
- **Medical volumes:** 3D U-Net and V-Net expect tensors shaped `[batch, channels, depth, height, width]`. Their dimensions should be divisible by the number of downsampling stages; 3D models can require substantial GPU memory.
- **Detection:** TorchVision detectors receive a list of images, each shaped `[C,H,W]`. During training, provide a matching list of target dictionaries containing `boxes` (float `[N,4]` in `xyxy` format) and `labels` (int64 `[N]`). Detection models return loss dictionaries in training mode and prediction dictionaries in evaluation mode.

The included code is reference implementation code, not a claim of benchmark superiority. Validate tensor shapes, dataset conventions, preprocessing, loss definitions and evaluation metrics for each experiment. Pretrained checkpoints may need to be downloaded separately. Medical models are research tools and are not validated for clinical use.

---

## Getting Started

### Requirements

- Python 3.10 or later
- PyTorch
- TorchVision (for relevant datasets and pretrained vision utilities)
- NumPy
- Matplotlib
- Pillow
- pytest (for tests, when available)

Install the dependencies:

```bash
git clone https://github.com/Arafat-shuvo/CNN-Model-Dictionary.git
cd CNN-Model-Dictionary

python -m venv .venv
source .venv/bin/activate

python -m pip install --upgrade pip
pip install -r requirements.txt
```

For NVIDIA GPU acceleration, install a PyTorch build compatible with your system by following the official [PyTorch installation guide](https://pytorch.org/get-started/locally/).

## Recommended Learning Path

1. Start with convolution, filters, padding, stride, pooling, and feature maps.
2. Implement LeNet-5 and AlexNet to understand basic CNN building blocks.
3. Study VGG to understand depth and repeated convolution blocks.
4. Move to ResNet and learn residual connections.
5. Explore Inception, DenseNet, and efficient CNN families.
6. Learn encoder-decoder networks through U-Net and its variants.
7. Study object detection architectures such as YOLO and Faster R-CNN.
8. Explore 2D and 3D medical image segmentation architectures.

## Experiment and Evaluation Guidelines

For meaningful model comparisons:

- Use the same dataset split when comparing architectures.
- Document preprocessing, image size, batch size, optimizer, learning rate, scheduler, and number of epochs.
- Fix and report random seeds where possible.
- Keep training, validation, and test data separate.
- Select metrics appropriate to the task.

Examples of useful metrics:

| Task | Common metrics |
|---|---|
| Classification | Accuracy, Precision, Recall, F1-score, ROC-AUC |
| Segmentation | Dice score, IoU, Precision, Recall, Hausdorff Distance |
| Object detection | mAP, Precision, Recall, IoU |

Do not compare results produced with different data splits or evaluation protocols as if they were directly equivalent.

## Medical Imaging Research Notes

Medical imaging experiments require particular care:

- Prevent patient-level data leakage between training, validation, and test sets.
- Document modality, annotation format, image orientation, spacing, and preprocessing.
- For volumetric data, distinguish 2D slice-based methods from 3D volume-based methods.
- Report class-wise metrics where appropriate, especially for imbalanced segmentation tasks.
- Treat model outputs as research results, not clinical diagnoses.

## Contribution

Contributions are welcome. You can help by:

1. Adding a missing architecture or improving an existing implementation.
2. Improving architecture explanations and diagrams.
3. Adding unit tests for tensor shapes and model behavior.
4. Providing reproducible training and evaluation scripts.
5. Reporting bugs, documentation issues, or suggestions through GitHub Issues.
6. Submitting focused Pull Requests with a clear description of the change.

Please include references for architecture-specific implementations and papers.

## References and Further Reading

- [PyTorch Documentation](https://pytorch.org/docs/stable/index.html)
- [TorchVision Models](https://pytorch.org/vision/stable/models.html)
- [Papers With Code](https://paperswithcode.com/)
- [arXiv](https://arxiv.org/)

Original research papers should be cited in the README of the corresponding model directory as implementations are added.

## Disclaimer

This repository is an educational and research reference. Implementations may be simplified and should be checked against original papers and trusted reference implementations. No model in this repository is validated for clinical use.

## License

This project is distributed under the MIT License. See [LICENSE](LICENSE) for details.

---

**Maintainer:** [Arafat-shuvo](https://github.com/Arafat-shuvo)


---

## Learning Wiki

A structured learning guide is available in the [Wiki documentation](docs/wiki/Home.md). It covers CNN fundamentals, architecture families, classification, segmentation, object detection, medical imaging, training, evaluation and terminology.

**Start here:** [CNN Model Dictionary Wiki](docs/wiki/Home.md)
