# CNN Model Dictionary — Wiki

Welcome to the learning and research wiki for **Convolutional Neural Networks (CNNs)**. This guide explains the concepts behind the architectures in this repository and connects the theory to practical PyTorch experimentation.

> **Scope:** This wiki is an educational companion to the model code. A model folder or architecture diagram does not by itself mean that a complete implementation, pretrained checkpoint, benchmark, or clinical validation is available.

## Start here

- [CNN Fundamentals](CNN-Fundamentals.md) — tensors, convolution, filters, padding, stride, pooling, activations and receptive fields.
- [Architecture Families](Architecture-Families.md) — how major CNN design ideas evolved.
- [Classification Architectures](Classification-Architectures.md) — LeNet, AlexNet, VGG, ResNet and modern backbones.
- [Segmentation Architectures](Segmentation-Architectures.md) — FCN, U-Net, U-Net++, Attention U-Net, ResUNet and DeepLabV3.
- [Object Detection](Object-Detection.md) — YOLO, SSD and Faster R-CNN.
- [Medical Image Analysis](Medical-Image-Analysis.md) — 2D/3D segmentation, V-Net, DenseUNet and nnU-Net.
- [Training and Evaluation](Training-and-Evaluation.md) — reproducible experiments and task-appropriate metrics.
- [Glossary](Glossary.md) — important terms in plain language.
- [References](References.md) — foundational papers and official resources.

## How to use this repository

1. Start with the fundamentals if convolutional networks are new to you.
2. Read a family page to understand the design problem an architecture addresses.
3. Open the corresponding model folder and study its architecture README and diagram.
4. Inspect `model.py` before assuming the implementation exactly matches a paper.
5. Run a small shape/forward-pass test before training.
6. Record the dataset split, preprocessing, configuration, seed, metrics and hardware.

## Repository map

| Folder | Main topic |
|---|---|
| `01_Basic_CNN` | LeNet-5, AlexNet, ZFNet |
| `02_VGG` | VGG11, VGG16, VGG19 |
| `03_ResNet` | ResNet18, ResNet34, ResNet50, ResNet101 |
| `04_Inception` | Multi-branch convolution |
| `05_DenseNet` | Dense feature connectivity |
| `06_EfficientNet` | Compound scaling |
| `07_MobileNet` | Efficient mobile CNNs |
| `08_ResNeXt` | Grouped transformations |
| `09_ConvNeXt` | Modernized convolutional networks |
| `10_ShuffleNet` | Lightweight channel mixing |
| `11_Segmentation` | Semantic segmentation |
| `12_Object_Detection` | Object detection |
| `13_Medical_Image_Analysis` | Biomedical image analysis |

## Important research principles

- Compare models using the same data split and evaluation protocol.
- Split medical data at patient level before extracting slices or patches.
- Never tune model choices against the held-out test set.
- Report limitations and failure cases, not only the best metric.
- Treat medical AI models as research tools unless independently validated for clinical use.
