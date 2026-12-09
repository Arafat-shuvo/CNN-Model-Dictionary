# 03. ResNet Architectures

> Models: ResNet18 · ResNet34 · ResNet50 · ResNet101

## Overview
ResNet uses shortcut connections so a block learns a residual change instead of the complete mapping. This helps optimization as networks become deeper.

## Model comparison

| Model | Depth | Residual block | Stage layout | Summary |
|---|---:|---|---|---|
| **ResNet18** | 18 | Basic: 2 × 3×3 conv | [2, 2, 2, 2] | Compact baseline |
| **ResNet34** | 34 | Basic: 2 × 3×3 conv | [3, 4, 6, 3] | Deeper basic-block network |
| **ResNet50** | 50 | Bottleneck: 1×1 → 3×3 → 1×1 | [3, 4, 6, 3] | Higher-capacity bottleneck model |
| **ResNet101** | 101 | Bottleneck: 1×1 → 3×3 → 1×1 | [3, 4, 23, 3] | Deep feature extractor |

## Understand the differences
- **ResNet18 vs ResNet34:** both use basic blocks; ResNet34 repeats more blocks.
- **ResNet34 vs ResNet50:** ResNet50 changes to bottleneck blocks. The 1×1 layers reduce and expand channels around the 3×3 operation.
- **ResNet50 vs ResNet101:** same general bottleneck design, but ResNet101 has many more blocks in stage three.
- A shortcut adds the block input to its transformed output. A projection shortcut aligns dimensions when required.

## Which one should you choose?
- **ResNet18:** limited compute, quick experiments and compact baselines.
- **ResNet34:** deeper basic-block alternative.
- **ResNet50:** common transfer-learning backbone for classification and encoder-based tasks.
- **ResNet101:** extra capacity when data and compute justify it.

## Practical evaluation
Compare with the same split, input size and fine-tuning policy. Report macro-F1 for imbalanced data, plus latency and peak memory—depth alone does not identify the best model.

## Repository implementation
Each variant has a separate folder and model.py entry point. Check the constructor and supported options.

## Reference
He et al., *Deep Residual Learning for Image Recognition* (2015).
