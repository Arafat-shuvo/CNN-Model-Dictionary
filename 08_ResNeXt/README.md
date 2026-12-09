# ResNeXt Family — Complete Architecture Guide

ResNeXt is a residual CNN that uses grouped convolution to create multiple parallel transformations inside a bottleneck block. Its defining design variable is cardinality: the number of groups used in the grouped spatial convolution.

## ResNeXt bottleneck diagram

```mermaid
flowchart TD
 X["Input feature tensor"] --> RED["1×1 Conv: reduce channels"]
 RED --> BN1["BatchNorm + ReLU"]
 BN1 --> GROUP["3×3 Grouped Conv: cardinality C"]
 GROUP --> BN2["BatchNorm + ReLU"]
 BN2 --> EXP["1×1 Conv: expand channels"]
 EXP --> BN3["BatchNorm"]
 X --> SK["Identity / 1×1 projection shortcut"]
 BN3 --> ADD["Element-wise addition"]
 SK --> ADD
 ADD --> OUT["ReLU output"]
```

## Grouped convolution explained

A normal convolution connects every output channel to all input channels. A grouped convolution splits input channels into groups. Each group performs its own convolution using only its subset of channels. The group outputs are combined in the output tensor. This reduces cross-channel connectivity within the spatial operation and creates multiple transformation paths.

The first 1×1 convolution adjusts channel width before the grouped 3×3 convolution. The final 1×1 convolution mixes the group outputs and restores the block's output width. A residual shortcut is added to the transformed branch. If the dimensions change, a projection shortcut aligns the shapes.

## Cardinality and notation

A model described as 32×4d uses 32 groups and a per-group width of 4 in the bottleneck's grouped transformation. Cardinality is distinct from depth (number of layers) and width (channels). ResNeXt increases representational diversity by using more groups, rather than only making a conventional convolution wider.

## Full network structure

```mermaid
flowchart TD
 I["Input image"] --> STEM["7×7 Conv + BN + ReLU + MaxPool"]
 STEM --> S1["Residual stage: bottleneck blocks, 256 output channels"]
 S1 --> S2["Residual stage: bottleneck blocks, 512 output channels"]
 S2 --> S3["Residual stage: bottleneck blocks, 1024 output channels"]
 S3 --> S4["Residual stage: bottleneck blocks, 2048 output channels"]
 S4 --> GAP["Global average pooling"]
 GAP --> FC["Classifier"]
```

The four residual stages progressively reduce spatial resolution and increase channel width. The first block of a stage commonly downsamples and uses a projection shortcut. Remaining blocks preserve the stage dimensions.

## Common variants

ResNeXt50_32x4d uses the 50-layer bottleneck stage layout with cardinality 32 and 4d group width. ResNeXt101_32x8d is deeper and uses a wider per-group transformation. Exact stage counts and channel widths should be verified in the implementation.

## ResNeXt versus Inception

Inception exposes parallel branches with different operations, such as 1×1, 3×3, 5×5, and pooling, then concatenates their outputs. ResNeXt uses grouped convolution within a bottleneck, giving multiple transformations with a uniform operation and residual addition.

## Implementation note

Check the grouped-convolution `groups` value, bottleneck width, stage depths, stride placement, and projection shortcut in `model.py`.
