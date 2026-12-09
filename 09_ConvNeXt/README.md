# 09. ConvNeXt Architectures

> Family variants: ConvNeXt-Tiny · Small · Base · Large · ConvNeXt V2

## Overview
ConvNeXt is a modernized convolutional network. It keeps convolution at its core but adopts design choices associated with newer vision architectures, showing that carefully designed CNNs remain competitive.

## Variant comparison

| Variant | Relative scale | Typical use | Trade-off |
|---|---|---|---|
| **ConvNeXt-Tiny** | Smallest common variant | Practical starting point | Lowest compute among these four |
| **ConvNeXt-Small** | Larger | More capacity | Higher memory and latency |
| **ConvNeXt-Base** | Larger again | General-purpose backbone | Needs more compute |
| **ConvNeXt-Large** | Largest | High-resource experiments | Expensive to train and deploy |
| **ConvNeXt V2** | Updated family | Adds revised training recipe and components such as GRN | Not simply another size in the original series |

## Core block
A typical ConvNeXt block uses a 7×7 depthwise convolution, LayerNorm, channel expansion, GELU, projection and a residual connection. Stage downsampling gradually reduces spatial size and increases channel width.

## Compare with ResNet
ResNet commonly uses 3×3 convolutions in residual blocks and batch normalization. ConvNeXt uses larger depthwise kernels, LayerNorm and a modernized block layout. Both use residual shortcuts, but their internal operations differ.

## When to use
Start with Tiny when compute is limited. Move to Small or Base if validation performance justifies the cost. Large is best reserved for settings with enough data and hardware. For edge deployment, compare with MobileNet or EfficientNet.

## Experiment checklist
Compare under identical data splits and input resolution. Report accuracy, macro-F1, parameter count, latency and peak memory. Document pretrained weights and fine-tuning strategy.

## Repository implementation
This folder contains model.py. Inspect it to identify the exact ConvNeXt variant available; the family comparison does not imply all sizes are implemented.

## Reference
Liu et al., *A ConvNet for the 2020s* (2022).
