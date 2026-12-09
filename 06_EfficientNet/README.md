# EfficientNet Architectures

EfficientNet focuses on balancing network depth, width, and input resolution instead of scaling only one dimension. Its original family uses a mobile inverted bottleneck convolution (MBConv) as the main building block and applies compound scaling to create larger variants.

## MBConv block

An MBConv block typically expands the input channels with a 1×1 pointwise convolution, applies a depthwise spatial convolution to each channel, and projects the result back to a narrower output channel space with another 1×1 convolution. The depthwise convolution performs spatial filtering independently per channel; the pointwise convolution mixes information across channels.

Squeeze-and-Excitation (SE) recalibrates channels. It globally summarizes each channel, passes the summary through a small gating network, and scales the feature channels according to the learned channel weights. When input and output dimensions match and the block configuration allows it, a residual shortcut connects the block input to its output. EfficientNet also uses Swish/SiLU-style activation in its original design.

**Flow:** Expand channels → Depthwise convolution → SE channel recalibration → Pointwise projection → optional residual addition.

## Stem, stages, and head

The network begins with a stem convolution. A sequence of MBConv stages progressively changes spatial resolution and channel width. A final convolutional head expands features before global average pooling and a classification layer. Different stages use different kernel sizes, expansion ratios, repeats, and strides.

## Compound scaling

EfficientNet's scaling method increases depth, width, and input resolution together using a coordinated scaling rule. The intention is to maintain a balanced architecture: more layers alone may not exploit additional channels or higher-resolution inputs, while increasing resolution alone may not provide enough feature capacity. The B0 model is the baseline; B1 through B7 are progressively scaled configurations.

## Architectural comparison

| Variant | Relationship to baseline | Architectural implication |
|---|---|---|
| EfficientNet-B0 | Baseline configuration | Smallest starting point in the original B0–B7 family |
| EfficientNet-B1–B3 | Gradually scaled depth, width, and resolution | Moderate increases in representational capacity and compute |
| EfficientNet-B4–B5 | Larger compound-scaled configurations | More capacity with greater memory and latency requirements |
| EfficientNet-B6–B7 | Largest configurations in the original family | High compute and input-resolution demands |

## EfficientNet versus MobileNet

Both use efficient convolutional ideas such as depthwise separable operations or inverted bottlenecks. EfficientNet's defining contribution is compound scaling across depth, width, and resolution, combined with MBConv and SE in the original family. MobileNet's family is more explicitly organized around mobile deployment and latency-conscious building blocks; its versions use different block designs.

**Repository note:** This folder currently contains a family-level `model.py`, not separate B0–B7 directories. Verify the implemented variant and input resolution in code before training or reporting results.
