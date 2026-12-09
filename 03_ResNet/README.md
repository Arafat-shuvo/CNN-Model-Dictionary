# ResNet Architectures

ResNet (Residual Network) addresses the optimization difficulty that can appear when ordinary CNNs become very deep. Its central idea is the shortcut connection: a block learns a residual transformation and adds the block input back to that transformation.

## Residual learning

Instead of directly learning a mapping H(x), a residual block learns F(x) and produces y = F(x) + x. The shortcut gives information and gradients a direct path through the network. When input and output dimensions differ, a projection shortcut—commonly a 1×1 convolution, sometimes with stride—matches the dimensions before addition.

A residual stage usually contains multiple blocks. Downsampling occurs at stage transitions, where spatial resolution is reduced and channel width increases. Batch normalization and ReLU are used around convolution operations in the standard designs.

**Basic block flow:** Input → 3×3 Conv → BatchNorm → ReLU → 3×3 Conv → BatchNorm → Add shortcut → ReLU.

## BasicBlock: ResNet18 and ResNet34

ResNet18 and ResNet34 use the BasicBlock. Each block contains two 3×3 convolutions. The shortcut is an identity mapping when tensor dimensions match; otherwise, a projection/downsampling shortcut aligns the tensors. ResNet18 uses fewer blocks per stage, while ResNet34 adds more BasicBlocks. Their internal block design remains the same.

## Bottleneck: ResNet50 and ResNet101

ResNet50 and ResNet101 use a bottleneck block with a 1×1 → 3×3 → 1×1 convolution sequence. The first 1×1 convolution reduces channel width, the 3×3 convolution performs spatial feature extraction, and the final 1×1 convolution expands the channels again. This arrangement controls computation while allowing deeper networks. The shortcut is added after the residual branch; a projection is used when dimensions do not match.

ResNet101 repeats bottleneck blocks more often than ResNet50. It increases depth and representational capacity but also increases training and inference cost.

**Bottleneck flow:** Input → 1×1 channel reduction → 3×3 spatial convolution → 1×1 channel expansion → Add shortcut → Activation.

## Architectural comparison

| Model | Residual block | Main structural change | What it means |
|---|---|---|---|
| ResNet18 | BasicBlock: 3×3, 3×3 | Fewer blocks | Compact residual baseline |
| ResNet34 | BasicBlock: 3×3, 3×3 | More blocks than ResNet18 | More depth with the same block design |
| ResNet50 | Bottleneck: 1×1, 3×3, 1×1 | Switches to bottleneck blocks | Deeper network with controlled channel computation |
| ResNet101 | Bottleneck: 1×1, 3×3, 1×1 | More bottleneck blocks than ResNet50 | Greater depth and cost |

## Why the shortcut matters

The residual addition is element-wise, so the two branches must have matching tensor shapes. Identity shortcuts add no learned transformation. Projection shortcuts use a learned mapping to match channels and/or spatial size. This is different from U-Net skip connections: ResNet adds the block input to the block output, while U-Net commonly concatenates encoder features with decoder features at matching resolutions.

**Repository note:** The current subfolders are ResNet18, ResNet34, ResNet50, and ResNet101. Confirm block counts, stride placement, and normalization details from the corresponding implementation.
