# 06. EfficientNet Architectures

> Family: EfficientNet B0–B7 · EfficientNetV2

## Overview
EfficientNet balances network depth, width and input resolution using **compound scaling**. Instead of making a model deeper or wider in isolation, it scales all three dimensions together.

## Variant comparison

| Variant | Relative size | Typical role | Trade-off |
|---|---|---|---|
| **B0** | Smallest baseline | Efficient starting point | Lower capacity than larger variants |
| **B1–B3** | Gradually larger | Moderate accuracy/compute needs | Increasing memory and latency |
| **B4–B5** | Large | Higher-capacity classification | Requires more compute and larger inputs |
| **B6–B7** | Very large | High-resource settings | Expensive training and inference |
| **EfficientNetV2** | Redesigned family | Faster training in many settings | Different block/stage design; not simply another B-size |

## Core building blocks
EfficientNet commonly uses **MBConv** blocks: channel expansion → depthwise convolution → squeeze-and-excitation channel recalibration → projection. Some blocks include a skip connection when shapes allow it. EfficientNetV2 also uses fused-MBConv in parts of the network.

Compound scaling is commonly expressed as depth = α^φ, width = β^φ and resolution = γ^φ, with coefficients selected under a compute constraint.

## When to use
- Start with **B0** when compute is limited or you need a quick baseline.
- Try **B1–B3** for a moderate increase in capacity.
- Consider **B4+** only when data, resolution and GPU memory support it.
- Consider **EfficientNetV2** when training speed and its updated block design are important.

## Important caution
Higher model size does not guarantee better validation performance. Resolution, augmentation, learning-rate schedule, pretrained weights and dataset size all matter.

## Repository implementation
This folder has model.py. Inspect it to confirm the exact variant and constructor available; the family table does not imply every variant is implemented.

## Reference
Tan & Le, *EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks* (2019).
