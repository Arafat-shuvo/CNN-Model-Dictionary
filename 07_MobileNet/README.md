# 07. MobileNet Architectures

> Family: MobileNetV1 · MobileNetV2 · MobileNetV3

## Overview
MobileNet targets mobile, embedded and edge devices. Its key idea is to reduce computation using depthwise-separable convolutions and efficient building blocks.

## Version comparison

| Version | Main building block | Key idea | Practical trade-off |
|---|---|---|---|
| **MobileNetV1** (2017) | Depthwise-separable convolution | Separate spatial filtering from channel mixing | Simple and efficient; less expressive than later designs |
| **MobileNetV2** (2018) | Inverted residual + linear bottleneck | Expand channels, apply depthwise convolution, project to a narrow representation | Strong efficiency/accuracy balance |
| **MobileNetV3** (2019) | Updated inverted residual blocks, SE and hardware-aware choices | Combines architecture-search insights and efficient operations | Often stronger edge performance; more design complexity |

## Understand the building blocks
- **Depthwise convolution:** one spatial filter per input channel.
- **Pointwise convolution:** 1×1 convolution that mixes channels.
- **Inverted residual:** expands channels inside the block and projects back to a narrow output.
- **Linear bottleneck:** avoids a strong nonlinearity at the narrow projection output.
- **SE block:** learns channel-wise importance weights.

## Which version should you choose?
- **V1:** learn depthwise-separable convolution and build a simple lightweight baseline.
- **V2:** a general-purpose lightweight backbone and common transfer-learning option.
- **V3:** consider for mobile deployment when the target runtime supports its operations efficiently.

## Deployment matters
Fewer FLOPs do not always mean lower real-world latency. Benchmark on the target device with the same batch size and input resolution. Record model size, latency, memory and accuracy.

## Repository implementation
This directory contains model.py. Check it for the exact MobileNet variant and constructor exposed by this project.

## References
Howard et al., *MobileNets* (2017); Sandler et al., *MobileNetV2* (2018); Howard et al., *Searching for MobileNetV3* (2019).
