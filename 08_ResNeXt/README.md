# ResNeXt Architectures

ResNeXt extends residual networks with a multi-branch transformation called a cardinality-based block. Its central idea is to split the transformation into multiple parallel paths, apply similar operations in each path, and aggregate their outputs. The number of parallel paths is called cardinality.

## Grouped transformations

A ResNeXt bottleneck commonly follows a 1×1 → 3×3 grouped convolution → 1×1 pattern. The first 1×1 convolution adjusts channel width. The 3×3 grouped convolution divides channels into groups so each group processes a subset of channels. The final 1×1 convolution combines the group outputs and restores the required channel dimension. A residual shortcut is added, as in ResNet.

The grouped 3×3 convolution is a compact way to represent multiple transformations. Increasing cardinality increases the number of groups/parallel transformations while keeping the overall block pattern similar. The grouped operations must be configured so their channel dimensions are divisible by the group count.

**Flow:** Input → 1×1 channel reduction → 3×3 grouped convolution → 1×1 channel expansion → Add residual shortcut → Activation.

## Cardinality and width

ResNeXt is often described using notation such as 32×4d: 32 groups (cardinality) with a per-group width of 4. The exact internal channel dimensions depend on the implementation and stage. The design emphasizes cardinality as a way to increase representational diversity, alongside depth and width.

## Common variants

**ResNeXt50_32x4d** uses a 50-layer residual bottleneck architecture with grouped transformations and cardinality 32, with a per-group width configuration of 4d.

**ResNeXt101_32x8d** uses a deeper 101-layer network and a wider per-group configuration. It therefore increases both depth and the capacity of grouped transformations, with a corresponding rise in compute and memory use.

## Architectural comparison

| Model | Depth | Grouped transformation | Architectural consequence |
|---|---|---|---|
| ResNeXt50_32x4d | 50-layer family configuration | 32 groups, 4d per-group width | Moderate-depth cardinality-based residual model |
| ResNeXt101_32x8d | 101-layer family configuration | 32 groups, 8d per-group width | Deeper and wider grouped transformations; higher resource demand |

## ResNeXt versus ResNet

Both use residual shortcuts and bottleneck-style stages. Standard ResNet uses a regular convolution in the bottleneck's spatial transformation. ResNeXt uses grouped convolution, which creates multiple transformation groups within the same block. This is not the same as Inception: Inception uses visibly different parallel branches (different kernel paths) and concatenates their outputs, while ResNeXt uses grouped transformations within a unified residual bottleneck.

**Repository note:** This folder currently contains a family-level `model.py`, not named variant subfolders. The common variants above are explanatory references; verify actual group count and width from the implementation.
