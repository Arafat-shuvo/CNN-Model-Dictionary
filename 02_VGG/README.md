# 02. VGG Architectures

> Models: VGG11 · VGG16 · VGG19

## Overview
VGG networks use a simple, regular design: stacks of small 3×3 convolutions separated by pooling layers. Their main difference is depth.

## Model comparison

| Model | Convolutional layers | Convolution pattern by stage | Main trade-off |
|---|---:|---|---|
| **VGG11** | 8 | 1, 1, 2, 2, 2 | Lightest VGG; lower capacity |
| **VGG16** | 13 | 2, 2, 3, 3, 3 | Practical balance of depth and cost |
| **VGG19** | 16 | 2, 2, 4, 4, 4 | Deepest and most computationally demanding |

*The standard model names count learnable weight layers, including three fully connected layers. The table lists convolutional layers only.*

## Understand the differences
- All three use repeated 3×3 convolutions and 2×2 max pooling.
- **VGG11** is a useful starting point when compute is limited.
- **VGG16** adds depth and is a widely used pretrained feature extractor.
- **VGG19** adds still more convolutional layers; extra depth does not guarantee better results on every dataset.
- VGG has no residual shortcuts, unlike ResNet.

## When to use
Use VGG to learn feature extraction or as a transfer-learning baseline. If memory, speed or deployment size matters, compare it with ResNet, MobileNet or EfficientNet.

## Experiment checklist
Keep input resolution, pretrained-weight policy, augmentation and data split identical. Compare validation accuracy and macro-F1 alongside parameter count, latency and GPU memory. Select checkpoints using validation data.

## Repository implementation
Open VGG11/, VGG16/ or VGG19/ and inspect model.py for the constructor and expected tensor dimensions.

## Reference
Simonyan & Zisserman, *Very Deep Convolutional Networks for Large-Scale Image Recognition* (2014).
