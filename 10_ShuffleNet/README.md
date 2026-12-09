# 10. ShuffleNet Architectures

> Family: ShuffleNet V1 · ShuffleNet V2

## Overview
ShuffleNet targets devices with limited compute. It uses grouped pointwise convolution to reduce operations and **channel shuffle** to let information move between channel groups.

## Version comparison

| Version | Main idea | Block design | Practical trade-off |
|---|---|---|---|
| **ShuffleNet V1** (2017) | Grouped 1×1 convolution + channel shuffle | Pointwise group conv, depthwise conv and channel shuffle | Low theoretical computation; grouped operations may not be fast on every device |
| **ShuffleNet V2** (2018) | Hardware-aware design guidelines | Channel split, efficient branches, depthwise convolution and channel shuffle | Focuses on real speed and memory access, not FLOPs alone |

## What is channel shuffle?
Grouped convolution divides channels into groups. Without communication, information can become isolated. Channel shuffle reshapes channels into groups, transposes group and within-group axes, then flattens them. The next grouped convolution can receive information from different previous groups.

## V1 vs V2 in simple terms
V1 primarily reduces arithmetic cost through grouped convolution. V2 emphasizes practical speed: avoid excessive group convolution, reduce memory access and keep split/concat operations efficient. Therefore, fewer FLOPs alone do not reliably predict runtime.

## When to use
Use ShuffleNet to learn efficient CNN design or target constrained hardware. Benchmark on the actual device; include MobileNet and EfficientNet as lightweight comparisons.

## Evaluation checklist
Record accuracy, macro-F1, model size, measured latency, throughput and memory. Use identical batch size, input resolution and runtime settings.

## Repository implementation
This directory contains model.py. Inspect it to confirm the exact ShuffleNet version and configuration implemented here.

## References
Zhang et al., *ShuffleNet* (2017); Ma et al., *ShuffleNet V2: Practical Guidelines for Efficient CNN Architecture Design* (2018).
