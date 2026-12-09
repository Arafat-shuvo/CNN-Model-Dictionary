# 08. ResNeXt Architectures

> Common variants: ResNeXt-50 · ResNeXt-101 · grouped bottleneck designs

## Overview
ResNeXt extends residual networks with **cardinality**—the number of parallel transformations inside a block. Grouped convolutions let channel groups learn transformations in parallel, then aggregate their results.

## Variant comparison

| Variant | Depth | Typical block | Main difference |
|---|---:|---|---|
| **ResNeXt-50** | 50 | Grouped bottleneck | Lower-cost entry to aggregated residual learning |
| **ResNeXt-101** | 101 | Grouped bottleneck | Deeper feature extractor with higher compute demand |
| **32×4d** | Depends on depth | 32 groups, bottleneck width 4d | Common cardinality/width configuration |
| **Other group settings** | Depends on depth | Different cardinality and width | Trade capacity, memory and compute |

The notation 32×4d describes a design setting, not a separate network depth.

## ResNet vs ResNeXt
- **ResNet:** a residual block learns one main transformation, then adds the shortcut.
- **ResNeXt:** the residual transformation uses multiple grouped paths (aggregated transformations), then combines with the shortcut.
- Both use residual addition; ResNeXt adds cardinality as another capacity dimension.

## Strengths and limitations
**Strengths:** strong feature representations and a systematic way to increase cardinality without simply making the network deeper.

**Limitations:** grouped-convolution speed depends on hardware and kernel support. More groups do not guarantee faster inference.

## When to use
Choose ResNeXt to study grouped convolution and compare cardinality against depth or width. Use ResNet as a simpler baseline and measure actual latency before deployment.

## Repository implementation
This folder includes model.py. Inspect it to confirm which depth and group configuration are exposed; the table describes common family settings.

## Reference
Xie et al., *Aggregated Residual Transformations for Deep Neural Networks* (2017).
