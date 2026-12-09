# 3D U-Net for Volumetric Medical Image Segmentation

3D U-Net extends the U-shaped encoder–decoder to volumetric inputs. Instead of processing a single 2D slice, it applies 3D operations across depth, height, and width so the model can learn anatomical continuity between neighboring slices.

## Architecture diagram

```mermaid
flowchart TD
 I["3D volume: D×H×W×modalities"] --> E1["3D Encoder block: 3×3×3 Conv ×2"]
 E1 --> P1["3D pooling / strided Conv"]
 P1 --> E2["3D Encoder block"]
 E2 --> P2["3D pooling"]
 P2 --> E3["3D Encoder block"]
 E3 --> P3["3D pooling"]
 P3 --> B["3D Bottleneck"]
 B --> U3["3D up-convolution"]
 E3 --> C3["Concatenate 3D skip"]
 U3 --> C3
 C3 --> D3["3D Decoder block"]
 D3 --> U2["3D upsample"]
 E2 --> C2["Concatenate 3D skip"]
 U2 --> C2
 C2 --> D2["3D Decoder block"]
 D2 --> U1["3D upsample"]
 E1 --> C1["Concatenate 3D skip"]
 U1 --> C1
 C1 --> D1["3D Decoder block"]
 D1 --> OUT["1×1×1 Conv → voxel-wise logits"]
```

## Input and 3D convolution

The input tensor is typically `[batch, channels, depth, height, width]`. A 3×3×3 convolution learns spatial patterns across adjacent slices as well as within each slice. This enables the model to recognize structures that continue through the volume and reduces the slice-to-slice inconsistency that may occur in independent 2D predictions.

## Encoder

The encoder applies repeated 3D convolution blocks, often with normalization and ReLU. Pooling or strided convolution reduces the volume dimensions. Channels increase at deeper stages so the network can encode increasingly complex patterns while its spatial representation becomes coarser.

## Bottleneck

The deepest 3D feature tensor represents broad volumetric context. Because all three spatial dimensions have been reduced, each feature can depend on a larger region of the original scan.

## Decoder

Transposed 3D convolution or interpolation followed by convolution increases depth, height, and width. At each scale, the upsampled decoder feature is concatenated with the matching encoder feature. The skip carries precise boundaries and local detail; the decoder carries high-level volumetric context. Subsequent 3D convolutions fuse them.

## Output

A 1×1×1 convolution produces one logit volume per target class. The result is a voxel-wise segmentation. For multi-class output, softmax is typically applied over the class-channel dimension.

## Memory and patch training

3D activations are expensive because every feature map has depth as well as height and width. Training often uses patches or crops rather than the full scan. Voxel spacing matters: anisotropic scans may have much thicker slice spacing than in-plane pixel spacing, so isotropic 3×3×3 operations are not always ideal at every stage.

## 2D versus 3D U-Net

2D U-Net learns in-plane context and is usually lighter. 3D U-Net learns through-plane relationships but requires more GPU memory and careful handling of voxel spacing and patch size.

## Implementation note

Kernel sizes, pooling axes, patch size, normalization, and anisotropic operations vary. Confirm these details in `model.py` and the preprocessing configuration.
