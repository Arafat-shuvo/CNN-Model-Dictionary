# 05. DenseNet Architectures

> Family variants: DenseNet-121 · DenseNet-169 · DenseNet-201 · DenseNet-264

## Overview
DenseNet connects each layer to the feature maps produced by all earlier layers in the same dense block. It uses **concatenation**, not residual addition, to encourage feature reuse and information flow.

## Variant comparison

| Variant | Depth | Relative capacity / cost | Practical note |
|---|---:|---|---|
| **DenseNet-121** | 121 | Lowest among these common variants | Practical transfer-learning starting point |
| **DenseNet-169** | 169 | Higher | More depth and computation |
| **DenseNet-201** | 201 | Higher still | Useful when extra capacity helps |
| **DenseNet-264** | 264 | Highest | Heavy; needs sufficient resources |

Exact parameter count and runtime depend on implementation and classifier configuration.

## How dense connections work
Layer l receives the concatenation of all previous feature maps: x_l = H_l([x_0, x_1, ..., x_(l-1)]). Each layer adds a small number of channels, called the **growth rate**. Transition layers typically use batch normalization, 1×1 convolution and average pooling to reduce channels and spatial size.

## Strengths and limitations
**Strengths:** feature reuse, direct information flow and often good parameter efficiency relative to depth.

**Limitations:** concatenated activations can consume substantial memory. Repeated concatenation may also affect runtime depending on hardware and implementation.

## Choosing a variant
Start with DenseNet-121. Move to 169 or 201 only if validation results justify the extra cost. A deeper model is not automatically better, especially with small datasets.

## Experiment checklist
Keep preprocessing, split and pretrained-weight policy consistent. Report accuracy, macro-F1, parameter count, inference latency and peak memory. For medical datasets, split by patient before extracting slices or patches.

## Repository implementation
This directory provides model.py. Check its constructor to identify the exact configuration exposed here; the table describes common family variants.

## Reference
Huang et al., *Densely Connected Convolutional Networks* (2017).
