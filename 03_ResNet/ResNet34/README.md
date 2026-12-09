# ResNet34 — Complete Architecture

ResNet34 uses the same BasicBlock design and four-stage residual hierarchy as ResNet18, but repeats more BasicBlocks in each stage. The architecture is deeper without changing the type of residual unit.

## Architecture diagram

```mermaid
flowchart TD
 A["Input: 224×224×3"] --> C["Stem: 7×7 Conv, 64, stride 2 + BN + ReLU"]
 C --> P["3×3 MaxPool, stride 2"]
 P --> S1["Stage 1: 3 BasicBlocks, 64 channels"]
 S1 --> S2["Stage 2: 4 BasicBlocks, 128 channels; first block downsamples"]
 S2 --> S3["Stage 3: 6 BasicBlocks, 256 channels; first block downsamples"]
 S3 --> S4["Stage 4: 3 BasicBlocks, 512 channels; first block downsamples"]
 S4 --> G["Global average pooling"]
 G --> FC["Fully connected classifier"]
```

## BasicBlock

```mermaid
flowchart LR
 X["Input x"] --> C1["3×3 Conv + BN + ReLU"]
 C1 --> C2["3×3 Conv + BN"]
 X --> SK["Identity or 1×1 projection shortcut"]
 C2 --> ADD["Add"]
 SK --> ADD
 ADD --> R["ReLU output"]
```

The first convolution extracts spatial features; the second refines them. BatchNorm stabilizes intermediate activations. The residual branch is added to the shortcut before the final ReLU. When a block changes resolution or channel count, a 1×1 projection with the appropriate stride aligns the shortcut.

## Stage-by-stage explanation

The 7×7 stride-2 stem and 3×3 stride-2 max-pool reduce the input resolution before the residual stages. The stages use 64, 128, 256, and 512 channels. Their BasicBlock counts are 3, 4, 6, and 3 respectively. At each transition after the first stage, the first block downsamples spatially and increases channels; later blocks in that stage preserve the shape.

For a 224×224 input, the common feature resolutions are 56×56, 28×28, 14×14, and 7×7 after the four stages. Global average pooling collapses the final spatial dimensions, and a linear classifier produces class scores.

## ResNet34 versus ResNet18

Both use two-convolution BasicBlocks. ResNet34 adds more blocks, especially in the middle stages, allowing more sequential residual transformations at each resolution. The block's internal design, channel schedule, and final pooling/classifier pattern remain the same.

## Implementation note

This is the standard ImageNet ResNet34 configuration. Confirm the stem, padding, normalization, and final classifier in the local implementation.
