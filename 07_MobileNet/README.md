# MobileNet Architectures

MobileNet models are designed for efficient inference on devices with limited compute, memory, and power. Their main architectural tool is depthwise separable convolution, which separates spatial filtering from channel mixing.

## Depthwise separable convolution

A standard convolution simultaneously performs spatial filtering and combines input channels to create output channels. A depthwise separable convolution splits this into two steps:

- **Depthwise convolution:** applies a spatial filter independently to each input channel.
- **Pointwise convolution:** uses 1×1 filters to combine information across channels and create the desired output channels.

This factorization can reduce computation compared with a standard convolution. MobileNet architectures stack these efficient operations into feature-extraction stages, reducing spatial resolution as channels are expanded.

## MobileNetV1

MobileNetV1 is built primarily from depthwise separable convolution blocks. Each block performs depthwise convolution followed by pointwise convolution, typically with BatchNorm and ReLU-family activation. A standard convolution is used in the stem, followed by repeated separable-convolution stages. Width multiplier and resolution multiplier options let the user trade capacity and compute for deployment constraints.

**Block flow:** Depthwise Conv → BatchNorm / ReLU → Pointwise 1×1 Conv → BatchNorm / ReLU.

## MobileNetV2

MobileNetV2 introduces the inverted residual with a linear bottleneck. A block first expands a narrow input representation using a 1×1 convolution, applies depthwise spatial filtering, and then projects to a narrow output using a linear 1×1 convolution. The final projection avoids a non-linearity at the narrow bottleneck, helping preserve information. A residual shortcut is used when stride and channel dimensions permit.

**Block flow:** 1×1 expansion → Depthwise convolution → Linear 1×1 projection → optional shortcut addition.

## MobileNetV3

MobileNetV3 refines the inverted-residual design using hardware-aware architecture search and additional efficiency choices. It combines selected block configurations, squeeze-and-excitation in some blocks, and efficient activation functions such as h-swish. MobileNetV3-Large uses a larger configuration for greater capacity; MobileNetV3-Small is more compact for tighter resource budgets.

## Architectural comparison

| Model | Main block | Distinguishing feature | Design focus |
|---|---|---|---|
| MobileNetV1 | Depthwise separable convolution | Direct depthwise + pointwise factorization | Simple efficient CNN |
| MobileNetV2 | Inverted residual + linear bottleneck | Expand, filter, then project to a narrow linear representation | Efficient feature learning with shortcut connections |
| MobileNetV3 | Refined inverted residual blocks | Hardware-aware design, selected SE blocks and h-swish | Better deployment-oriented trade-offs |
| V3-Large vs V3-Small | Same V3 design principles | Different stage configuration and capacity | Different device and latency budgets |

## Important distinction

Depthwise convolution does not mix channels; pointwise convolution performs that mixing. In MobileNetV2/V3, the expansion layer temporarily increases channel width before spatial filtering. The linear bottleneck is the final projection, not the depthwise operation. These details distinguish the family from a plain stack of standard convolutions.

**Repository note:** This folder currently contains a family-level `model.py`, not separate V1/V2/V3 subfolders. The variants are described for architectural learning; inspect the code to identify what is implemented.
