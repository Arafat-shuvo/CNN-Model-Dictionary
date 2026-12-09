# ResNet18 — Complete Architecture

ResNet18 is an 18-layer residual CNN. Its feature extractor uses four stages of BasicBlocks. Each BasicBlock contains two 3×3 convolutions and an identity shortcut; a projection shortcut is used when spatial size or channel count changes.

## Architecture diagram

```mermaid
flowchart TD
 A["Input: 224×224×3"] --> C["Stem: 7×7 Conv, 64, stride 2 + BN + ReLU"]
 C --> P["3×3 MaxPool, stride 2"]
 P --> S1["Stage 1: 2 BasicBlocks, 64 channels"]
 S1 --> S2["Stage 2: 2 BasicBlocks, 128 channels; first block downsamples"]
 S2 --> S3["Stage 3: 2 BasicBlocks, 256 channels; first block downsamples"]
 S3 --> S4["Stage 4: 2 BasicBlocks, 512 channels; first block downsamples"]
 S4 --> G["Global average pooling"]
 G --> FC["Fully connected classifier"]
```

## BasicBlock internals

```mermaid
flowchart LR
 X["Input x"] --> C1["3×3 Conv"]
 C1 --> B1["BatchNorm + ReLU"]
 B1 --> C2["3×3 Conv"]
 C2 --> B2["BatchNorm"]
 X --> ID["Identity shortcut"]
 ID --> ADD["Element-wise addition"]
 B2 --> ADD
 ADD --> R["ReLU"]
```

Each block computes a residual function F(x) with two 3×3 convolutions, then adds x: y = ReLU(F(x) + x). The shortcut preserves a direct route for information and gradients. At a stage transition, the first block changes spatial resolution and channel width. A 1×1 projection shortcut with a matching stride maps the input to the residual branch's shape so addition is possible.

## Stage-by-stage explanation

The stem uses a 7×7 convolution with stride 2 to reduce the input resolution, followed by BatchNorm and ReLU. A 3×3 max-pool with stride 2 reduces it again. The first stage has two BasicBlocks at 64 channels and maintains the feature-map resolution. The next three stages use 128, 256, and 512 channels. The first block of each of these stages typically downsamples by stride 2; the second block keeps the new resolution.

For a 224×224 input, the usual spatial progression is approximately 112 after the stem convolution, 56 after max-pooling, then 56, 28, 14, and 7 across the four residual stages. Global average pooling reduces each 7×7 channel map to one value. The final linear layer maps the 512-dimensional vector to class logits.

## Why residual addition matters

A plain deep stack must learn every transformation through successive layers. A residual block can instead learn a correction to its input. If the correction is small, the shortcut still carries the original representation forward. The addition is element-wise, so both branches must have identical tensor shapes.

## Implementation note

This describes the common ImageNet ResNet18 stem and BasicBlock layout. Small-image variants often replace the 7×7 stem and max-pooling with a 3×3 stride-1 convolution. Verify the exact stem and downsampling stride in `model.py`.
