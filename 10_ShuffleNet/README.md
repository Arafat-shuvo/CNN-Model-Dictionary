# ShuffleNet Family — Complete Architecture Guide

ShuffleNet is designed for low-cost inference. It uses grouped pointwise convolutions to reduce channel-mixing computation and channel shuffle to allow information to move between groups. ShuffleNetV2 refines the design using channel split and branch operations with attention to real device latency and memory access.

## Channel shuffle operation

```mermaid
flowchart LR
 A["Input channels"] --> R["Reshape: groups × channels-per-group"]
 R --> T["Transpose group and channel axes"]
 T --> F["Flatten channel dimensions"]
 F --> O["Shuffled channels"]
```

Grouped 1×1 convolution divides channels into groups. Without communication between groups, repeated grouped operations can isolate feature information. Channel shuffle rearranges the channel order so the next grouped convolution receives a different mixture of channels.

## ShuffleNetV1 unit

```mermaid
flowchart TD
 X["Input"] --> G1["Grouped 1×1 Conv"]
 G1 --> SH["Channel Shuffle"]
 SH --> DW["3×3 Depthwise Conv"]
 DW --> G2["Grouped 1×1 Conv"]
 G2 --> ADD["Residual addition (stride 1)"]
 X --> SK["Identity shortcut"]
 SK --> ADD
 ADD --> Y["Output"]
```

For stride-1 units, the transformed branch is combined with an identity shortcut. For stride-2 units, the unit uses a downsampling branch and combines branch outputs by concatenation. The grouped pointwise layers reduce cost; the shuffle operation enables cross-group information flow.

## ShuffleNetV2 unit

```mermaid
flowchart TD
 X["Input channels"] --> SPLIT["Split channels into two branches (stride 1)"]
 SPLIT --> ID["Branch 1: identity"]
 SPLIT --> CONV["Branch 2: 1×1 Conv → 3×3 Depthwise Conv → 1×1 Conv"]
 ID --> CAT["Concatenate branches"]
 CONV --> CAT
 CAT --> SH["Channel Shuffle"]
 SH --> Y["Output"]
```

For stride 1, one half of the channels passes through unchanged, while the other half is transformed. The two branches are concatenated and shuffled. For stride 2, both branches perform transformations and downsample, then their outputs are concatenated and shuffled. This design aims to balance FLOPs with memory access and operator efficiency.

## Full network flow

A standard ShuffleNet begins with a convolution and pooling stem. It then stacks ShuffleNet units in multiple stages. Spatial resolution decreases at stage transitions, while channel width increases. Global average pooling summarizes the final feature maps and a linear classifier produces class scores.

## Width multipliers

ShuffleNetV2 x0.5, x1.0, x1.5, and x2.0 use different channel widths. A larger multiplier increases channel capacity and usually increases computation and memory. The basic unit structure remains the same.

## ShuffleNet versus MobileNet

MobileNet uses depthwise separable convolution and, in V2/V3, inverted residual bottlenecks. ShuffleNet adds grouped pointwise convolutions and channel shuffle to control cross-channel communication. ShuffleNetV2 uses split-transform-concatenate units to improve practical runtime characteristics.

## Implementation note

Confirm whether this repository implements V1 or V2, the width multiplier, group count, stage channels, and stride-2 unit behavior in `model.py`.
