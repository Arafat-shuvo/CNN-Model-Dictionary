# VGG11 — Complete Architecture

VGG11 is the shallower configuration in the VGG family. It uses a plain sequential CNN: small 3×3 convolutions are stacked into stages, and 2×2 max-pooling halves the spatial resolution between stages. Channel width increases as feature maps become smaller.

## Architecture diagram

```mermaid
flowchart TD
 A["Input: 224×224×3"] --> B1["Stage 1: Conv 3×3, 64 + ReLU"]
 B1 --> P1["MaxPool 2×2"]
 P1 --> B2["Stage 2: Conv 3×3, 128 + ReLU"]
 B2 --> P2["MaxPool 2×2"]
 P2 --> B3["Stage 3: Conv 3×3, 256 + ReLU × 2"]
 B3 --> P3["MaxPool 2×2"]
 P3 --> B4["Stage 4: Conv 3×3, 512 + ReLU × 2"]
 B4 --> P4["MaxPool 2×2"]
 P4 --> B5["Stage 5: Conv 3×3, 512 + ReLU × 2"]
 B5 --> P5["MaxPool 2×2"]
 P5 --> F["Flatten"]
 F --> FC["FC 4096 → FC 4096"]
 FC --> O["Class logits"]
```

## Layer-by-layer explanation

**Input and Stage 1.** The standard ImageNet configuration accepts a 224×224 RGB image. A 3×3 convolution creates 64 feature maps. A 3×3 kernel focuses on local neighborhoods while preserving spatial structure when stride 1 and padding 1 are used. ReLU follows the convolution.

**Stage 2.** Max-pooling reduces the feature-map width and height by half. A 3×3 convolution increases the channel count to 128. This lets the network represent more feature types at a lower spatial resolution.

**Stage 3.** Two 3×3 convolutions produce 256-channel features. Each convolution is followed by ReLU. Stacking two small filters increases the effective receptive field and inserts an extra non-linear transformation compared with one large filter.

**Stage 4.** Two more 3×3 convolutions increase the channels to 512. The features become more semantic and less tied to individual pixels.

**Stage 5.** Another pair of 3×3 convolutions retains 512 channels. A final max-pooling operation produces a compact high-level feature tensor.

**Classifier.** The feature tensor is flattened and passed through two 4096-unit fully connected layers, followed by the output layer. The original VGG classifier is large and parameter-heavy. Dropout is commonly used in the dense layers.

## Spatial-size intuition

With 224×224 input, five 2×2 stride-2 pooling operations reduce spatial resolution approximately as 224 → 112 → 56 → 28 → 14 → 7. The final feature map is typically 7×7×512 before flattening, assuming standard padding and pooling.

## Why VGG11 is useful

VGG11 demonstrates the VGG design principle with fewer convolution operations than VGG16 and VGG19. It has no residual shortcut, dense connectivity, or parallel Inception branch. Its architecture is easy to follow because each stage repeats the same small-kernel operation.

## Implementation note

This describes the standard VGG11 configuration. Verify input resolution, classifier, and whether batch normalization is included in the repository implementation.
