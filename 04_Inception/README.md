# Inception Family — Complete Architecture Guide

Inception networks use parallel branches to extract features at different spatial scales. A module receives one feature tensor, processes it through several paths, and concatenates the outputs along the channel dimension. The original GoogLeNet/Inception-v1 design is shown below; later versions factorize operations and Inception-ResNet adds residual connections.

## Inception-v1 module diagram

```mermaid
flowchart TD
 X["Input feature map"] --> B1["Branch 1: 1×1 Conv"]
 X --> B2["Branch 2: 1×1 reduction → 3×3 Conv"]
 X --> B3["Branch 3: 1×1 reduction → 5×5 Conv"]
 X --> B4["Branch 4: 3×3 MaxPool → 1×1 projection"]
 B1 --> CAT["Concatenate channels"]
 B2 --> CAT
 B3 --> CAT
 B4 --> CAT
 CAT --> Y["Output feature map"]
```

## GoogLeNet / Inception-v1 full network flow

```mermaid
flowchart TD
 I["Input image"] --> STEM["7×7 Conv, stride 2 → MaxPool → LRN"]
 STEM --> C2["1×1 Conv → 3×3 Conv → MaxPool"]
 C2 --> I3A["Inception 3a"]
 I3A --> I3B["Inception 3b"]
 I3B --> P3["MaxPool"]
 P3 --> I4A["Inception 4a"]
 I4A --> I4B["Inception 4b"]
 I4B --> I4C["Inception 4c"]
 I4C --> I4D["Inception 4d"]
 I4D --> I4E["Inception 4e"]
 I4E --> P4["MaxPool"]
 P4 --> I5A["Inception 5a"]
 I5A --> I5B["Inception 5b"]
 I5B --> GAP["Global average pooling"]
 GAP --> DROP["Dropout"]
 DROP --> FC["Linear classifier"]
 FC --> OUT["Class scores"]
 I4A -.-> AUX1["Auxiliary classifier"]
 I4D -.-> AUX2["Auxiliary classifier"]
```

## How an Inception module works

The 1×1 branch learns channel combinations cheaply. The 3×3 and 5×5 branches first use 1×1 reduction convolutions to reduce input channels, then apply spatial filters. The pooling branch preserves a pooled summary and uses a 1×1 projection to control its channel count. All branch outputs must have the same height and width so they can be concatenated.

Concatenation is not element-wise addition: it stacks the branch feature maps along channels. The next module receives all the multi-scale responses together. This lets the network learn whether local, medium-range, or larger patterns are useful.

## Full network stages

The stem quickly reduces input resolution with convolution and pooling. Early convolution layers prepare low-level feature maps. Inception modules then increase feature richness through parallel branches. Pooling layers between groups reduce spatial dimensions. The final stage applies global average pooling to convert each feature map into a single value, followed by dropout and a classifier.

GoogLeNet also used auxiliary classifiers attached to intermediate features during training. These provide additional gradient signals to earlier layers; they are not the primary final prediction path.

## Later Inception generations

**Inception-v2/v3** improve efficiency using factorized convolutions. A 5×5 convolution can be replaced by two 3×3 operations. An n×n operation can be factorized into 1×n followed by n×1. Batch normalization and carefully designed reduction modules are also used. The goal is to obtain a large receptive field with lower computational cost.

**Inception-ResNet** adds residual connections around Inception modules. The parallel branch outputs are concatenated, projected when needed, and added to the module input. The Inception branches provide multi-scale processing; residual addition helps optimization.

## Architectural comparison

| Variant | Core design | Key architecture idea |
|---|---|---|
| GoogLeNet / Inception-v1 | Parallel 1×1, 3×3, 5×5 and pooling branches | Multi-scale feature extraction |
| Inception-v2/v3 | Factorized and normalized Inception modules | More efficient large receptive fields |
| Inception-ResNet | Inception modules with residual shortcuts | Multi-scale branches plus residual learning |

## Implementation note

The folder currently has one family-level `model.py`. Record which Inception generation is implemented. Do not treat the v1 diagram as the exact layout of v3 or Inception-ResNet.
