# ResNet50 — Complete Architecture

ResNet50 is a 50-layer residual CNN built from bottleneck blocks. Each bottleneck uses a 1×1 convolution to reduce channels, a 3×3 convolution for spatial feature extraction, and a 1×1 convolution to expand channels. A shortcut is added to the transformed branch.

## Architecture diagram

```mermaid
flowchart TD
 A["Input: 224×224×3"] --> STEM["Stem: 7×7 Conv 64, stride 2 + BN + ReLU"]
 STEM --> MP["3×3 MaxPool, stride 2"]
 MP --> S1["Stage 1: 3 Bottleneck blocks; output 256 channels"]
 S1 --> S2["Stage 2: 4 Bottleneck blocks; output 512 channels"]
 S2 --> S3["Stage 3: 6 Bottleneck blocks; output 1024 channels"]
 S3 --> S4["Stage 4: 3 Bottleneck blocks; output 2048 channels"]
 S4 --> GAP["Global average pooling"]
 GAP --> FC["Linear classifier"]
```

## Bottleneck block internals

```mermaid
flowchart LR
 X["Input"] --> C1["1×1 Conv: reduce channels"]
 C1 --> B1["BN + ReLU"]
 B1 --> C2["3×3 Conv: spatial processing"]
 C2 --> B2["BN + ReLU"]
 B2 --> C3["1×1 Conv: expand channels"]
 C3 --> B3["BatchNorm"]
 X --> SK["Identity or 1×1 projection"]
 B3 --> ADD["Element-wise addition"]
 SK --> ADD
 ADD --> R["ReLU"]
```

The first 1×1 convolution reduces the channel width so the 3×3 convolution is cheaper. The 3×3 layer extracts spatial patterns. The final 1×1 convolution expands the representation to the block's output width. The shortcut is either identity or a learned 1×1 projection when dimensions differ. The residual and shortcut tensors are added element-wise.

## Stage-by-stage explanation

The stem reduces image resolution before the residual hierarchy. Stage 1 contains three bottleneck blocks and produces 256 channels. Stage 2 contains four blocks and produces 512 channels. Stage 3 contains six blocks and produces 1024 channels. Stage 4 contains three blocks and produces 2048 channels. The first block of each later stage changes resolution and channel width; remaining blocks refine features at that stage's resolution.

Global average pooling converts the final 7×7×2048 feature tensor into a 2048-dimensional vector for the classifier.

## Why use a bottleneck?

A direct 3×3 convolution at very high channel width is expensive. The 1×1 reduction narrows the representation before spatial convolution, and the 1×1 expansion restores the required width afterward. This allows ResNet50 to be deeper than BasicBlock networks while keeping computation manageable.

## Implementation note

The common ResNet50 uses bottleneck expansion factor 4. Some implementations place the stage-downsampling stride in different bottleneck convolutions (often called v1 versus v1.5 conventions). Check `model.py` for the exact stride placement.
