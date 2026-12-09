# ShuffleNet Architectures

ShuffleNet targets efficient inference on mobile and embedded hardware. It uses grouped pointwise convolution to reduce channel-mixing cost and channel shuffle to overcome the communication limitation introduced by grouping.

## Why channel shuffle is needed

A grouped 1×1 convolution divides channels into groups. Each group processes only its own subset, so information from one group cannot directly mix with channels in another group during that operation. Repeating grouped convolutions without cross-group communication can isolate information pathways.

Channel shuffle reshapes the channel dimension into a group structure, transposes the group and within-group axes, and flattens the result. This redistributes channels across groups before the next grouped convolution. The operation is a data rearrangement rather than a learned convolution.

## ShuffleNetV1 unit

The original ShuffleNet unit uses grouped 1×1 pointwise convolution, channel shuffle, depthwise 3×3 convolution, and another grouped pointwise convolution. For stride 1, the transformed branch is combined with the input using a shortcut strategy. For downsampling units, the architecture uses a stride-2 path and combines branch outputs by concatenation, increasing the output channel count.

**Flow:** Grouped 1×1 Conv → Channel Shuffle → Depthwise 3×3 Conv → Grouped 1×1 Conv → Shortcut / branch aggregation.

## ShuffleNetV2 unit

ShuffleNetV2 emphasizes practical memory access cost and platform efficiency, not only theoretical FLOPs. For stride 1, the input channels are split into two branches: one branch is kept as an identity path, while the other passes through pointwise, depthwise, and pointwise convolutions. The two branches are concatenated and channel-shuffled.

For stride 2, both branches perform transformations so spatial resolution is reduced; their outputs are concatenated and shuffled. This split-transform-concatenate pattern supports efficient computation and information exchange.

**Stride-1 flow:** Split channels → Identity branch + Conv branch → Concatenate → Channel Shuffle.

**Stride-2 flow:** Two transformation branches with downsampling → Concatenate → Channel Shuffle.

## Width variants

ShuffleNetV2 x0.5, x1.0, x1.5, and x2.0 refer to width configurations that scale channel capacity. Wider variants generally increase feature capacity as well as compute and memory. The core unit remains the same.

## Architectural comparison

| Design | Main operation | Information flow | Defining idea |
|---|---|---|---|
| ShuffleNetV1 | Grouped pointwise + depthwise convolution | Channel shuffle connects groups between operations | Reduce convolution cost while enabling cross-group communication |
| ShuffleNetV2 | Channel split, branch transform, concatenate, shuffle | One identity and one transform branch for stride 1 | Optimize practical speed and memory access |
| x0.5 / x1.0 / x1.5 / x2.0 | Same V2 unit with different widths | More or fewer channels per stage | Scale capacity to device constraints |

## ShuffleNet versus MobileNet

Both use depthwise convolution for efficiency. MobileNet's key building blocks are depthwise separable convolution (V1) and inverted residual/linear bottleneck blocks (V2/V3). ShuffleNet uses grouped pointwise convolutions and channel shuffle to manage channel communication, with V2 adding split branches and hardware-aware design.

**Repository note:** This folder currently contains a family-level `model.py`, not separate variant directories. Confirm whether the code implements V1 or V2 and its width multiplier before using the model.
