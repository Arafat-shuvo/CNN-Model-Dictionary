# DenseNet Family — Complete Architecture Guide

DenseNet connects each layer to all later layers within a dense block. Each layer receives a concatenation of the block input and all previous layer outputs. This makes earlier features directly reusable instead of forcing each layer to reconstruct them.

## Dense block diagram

```mermaid
flowchart TD
 X0["Input x₀"] --> L1["Layer 1: BN → ReLU → 1×1 Conv (bottleneck) → BN → ReLU → 3×3 Conv"]
 X0 --> C2["Concatenate [x₀, x₁]"]
 L1 --> C2
 C2 --> L2["Layer 2: BN → ReLU → 1×1 Conv → BN → ReLU → 3×3 Conv"]
 X0 --> C3["Concatenate [x₀, x₁, x₂]"]
 L1 --> C3
 L2 --> C3
 C3 --> LN["Continue dense layers"]
 LN --> Y["Dense block output"]
```

## Full DenseNet flow

```mermaid
flowchart TD
 I["Input image"] --> STEM["7×7 Conv + BN + ReLU + MaxPool"]
 STEM --> DB1["Dense Block 1"]
 DB1 --> T1["Transition: BN → 1×1 Conv → 2×2 AvgPool"]
 T1 --> DB2["Dense Block 2"]
 DB2 --> T2["Transition: BN → 1×1 Conv → AvgPool"]
 T2 --> DB3["Dense Block 3"]
 DB3 --> T3["Transition: BN → 1×1 Conv → AvgPool"]
 T3 --> DB4["Dense Block 4"]
 DB4 --> N["Final BatchNorm + ReLU"]
 N --> GAP["Global average pooling"]
 GAP --> FC["Classifier"]
```

## How dense connectivity works

Let the input to a dense block be x₀. Layer 1 computes x₁ = H₁(x₀). Layer 2 receives [x₀, x₁] and computes x₂. Layer 3 receives [x₀, x₁, x₂]. The square brackets represent channel-wise concatenation. Every layer therefore has direct access to features produced earlier in the same block.

A dense layer commonly uses BatchNorm, ReLU, and a 3×3 convolution. In bottleneck DenseNet designs, a 1×1 convolution first reduces the number of channels entering the 3×3 convolution. The growth rate determines how many new channels each dense layer contributes.

## Transition layers

Dense blocks increase channel count because each layer appends new feature maps. A transition layer controls this growth. It commonly applies BatchNorm, a 1×1 convolution for channel compression, and 2×2 average pooling to reduce spatial resolution. The next dense block receives the compressed representation.

## DenseNet121 / 169 / 201

These variants use the same overall stem → dense block → transition pattern. They differ in how many dense layers are distributed across the four blocks. Increasing depth adds more feature transformations and increases memory and compute. The exact block configuration should be read from the implementation rather than inferred from the name alone.

## DenseNet versus ResNet

ResNet adds a transformed tensor to its shortcut using element-wise addition. DenseNet concatenates the new features with all earlier features along channels. ResNet keeps the block output channel width controlled; DenseNet's channel width grows within a dense block and is compressed at transitions.

## Implementation note

This folder contains a family-level model file. Verify growth rate, block configuration, bottleneck setting, compression factor, and classifier in `model.py`.
