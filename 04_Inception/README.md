# 04. Inception / GoogLeNet

> Family: GoogLeNet (Inception v1) · Inception v2 · Inception v3 · Inception-ResNet

## Overview
Inception networks process feature maps through parallel branches and concatenate the outputs. Instead of choosing one filter size, an Inception block can learn features at several spatial scales. 1×1 convolutions reduce the cost of wider branches.

## Family comparison

| Variant | Main change | Why it matters | Trade-off |
|---|---|---|---|
| **GoogLeNet / v1** | Parallel 1×1, 3×3, 5×5 and pooling branches; auxiliary classifiers | Multi-scale feature extraction | More complex branch wiring |
| **Inception v2** | Factorized convolutions and batch-normalization improvements | Reduces computation and improves optimization | More design details |
| **Inception v3** | More extensive factorization and asymmetric convolutions | Efficiently captures wider context | More involved architecture |
| **Inception-ResNet** | Residual connections added to Inception-style blocks | Combines multi-branch features with residual learning | More complex and potentially memory-intensive |

## Understand the core idea
A sequential CNN applies one operation after another. An Inception block computes several transformations in parallel: 1×1, spatial convolution, and pooling branches. Their outputs are concatenated along the channel dimension.

**Concatenation is not addition:** concatenation increases channel count, while addition combines same-shaped tensors element by element.

## When to use
Inception is useful when multi-scale patterns matter and you want to study parallel feature extraction. For simpler baselines, begin with ResNet18 or VGG. For modern compute-aware baselines, compare EfficientNet or ConvNeXt.

## Evaluation checklist
Compare accuracy, macro-F1, latency, parameter count and peak memory under the same input size. Verify branch output dimensions before concatenation.

## Repository implementation
This folder contains model.py. Inspect it to identify the exact Inception variant implemented; the family comparison does not imply every variant is included in code.

## Reference
Szegedy et al., *Going Deeper with Convolutions* (2015).
