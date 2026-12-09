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
