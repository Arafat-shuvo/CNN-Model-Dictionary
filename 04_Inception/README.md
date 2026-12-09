# Inception Architectures

Inception networks are built around multi-branch feature extraction. Rather than choosing only one convolution kernel size at a layer, an Inception module processes the same input through parallel paths and combines their outputs along the channel dimension. This allows the network to capture patterns at different spatial scales.

## Inception module

A classic Inception module contains parallel branches such as a 1×1 convolution, a 1×1 convolution followed by a 3×3 convolution, a 1×1 convolution followed by a 5×5 convolution, and a pooling branch followed by a 1×1 projection. The branch outputs must have matching height and width, so they can be concatenated channel-wise.

The 1×1 convolutions are important bottleneck operations. They reduce channel count before expensive 3×3 or 5×5 operations, limiting computation. The pooling branch contributes a representation with a different local context. Concatenation preserves the information from all branches rather than summing them.

**Flow:** Input feature map → parallel 1×1 / 3×3 / 5×5 / pooling branches → channel concatenation → next stage.

## Evolution of the family

**GoogLeNet / Inception-v1** popularized the multi-branch module and used auxiliary classifiers at intermediate depths to provide additional training signals. Its design aimed to increase depth and width without allowing computation to grow as quickly as a naive wider network.

**Inception-v2 and Inception-v3** refined the module for more efficient computation. Factorized convolutions replace some expensive operations: a 5×5 operation can be represented by stacked 3×3 operations, and asymmetric factorization can represent an n×n operation using 1×n and n×1 operations. Batch normalization and carefully designed reduction modules are also important in these generations.

**Inception-ResNet** combines Inception-style parallel branches with residual connections. The concatenated branch representation is projected and added to the block input. Inception handles multi-scale feature extraction; the residual path supports optimization of a deeper network.

## Architectural comparison

| Design | Main building block | How branches are combined | Key architectural emphasis |
|---|---|---|---|
| Inception-v1 | Parallel 1×1, 3×3, 5×5 and pooling paths | Concatenation | Multi-scale features with 1×1 bottlenecks |
| Inception-v2/v3 | Factorized and normalized Inception modules | Concatenation | Lower-cost convolutions and efficient spatial processing |
| Inception-ResNet | Inception module plus residual path | Projected branch output is added to input | Multi-scale features with residual optimization |

## Important distinctions

Inception is not simply a deeper sequential CNN: each module has parallel paths. Its output channel count is the sum of the channels produced by its branches. Reduction modules downsample feature maps while increasing representational capacity. Auxiliary classifiers, where used, support training and are generally not the primary inference output.

**Repository note:** This folder currently contains a family-level `model.py` and no named model subfolders. The variants above explain the family; do not assume each variant has a separate implementation until its directory and code are added.
