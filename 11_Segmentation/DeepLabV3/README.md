# DeepLabV3 — Complete Architecture

DeepLabV3 is a semantic segmentation network designed to capture context at multiple spatial scales. Its key components are a feature-extraction backbone and Atrous Spatial Pyramid Pooling (ASPP), which applies parallel dilated convolutions at different rates.

## Architecture diagram

```mermaid
flowchart TD
 I["Input image"] --> B["CNN backbone"]
 B --> F["High-level feature map"]
 F --> A1["1×1 Conv branch"]
 F --> A2["3×3 Atrous Conv, rate r1"]
 F --> A3["3×3 Atrous Conv, rate r2"]
 F --> A4["3×3 Atrous Conv, rate r3"]
 F --> IMG["Image-level pooling"]
 IMG --> PROJ["1×1 Conv + upsample to feature size"]
 A1 --> CAT["Concatenate ASPP branches"]
 A2 --> CAT
 A3 --> CAT
 A4 --> CAT
 PROJ --> CAT
 CAT --> FUSE["1×1 Conv / normalization / activation"]
 FUSE --> DROP["Dropout (variant-dependent)"]
 DROP --> CLS["1×1 class predictor"]
 CLS --> UP["Upsample logits to input resolution"]
 UP --> OUT["Pixel-wise segmentation map"]
```

## Atrous convolution

Atrous (dilated) convolution inserts gaps between kernel elements. A 3×3 filter with dilation rate 1 is an ordinary 3×3 convolution. Larger dilation rates expand the receptive field without increasing the number of kernel weights or reducing feature-map resolution through additional pooling. If dilation becomes too large relative to the feature map, sampling can become sparse; ASPP uses multiple rates to cover different context ranges.

## ASPP branches

ASPP processes the same backbone feature map through parallel branches:
- A 1×1 convolution captures local channel combinations without expanding the spatial receptive field.
- Several 3×3 atrous convolutions capture context at different effective scales.
- An image-level pooling branch globally summarizes the feature map, projects the summary, and broadcasts it back to the feature-map size.

The branch outputs are concatenated along channels and fused by a projection convolution. This creates a representation containing local, medium-range, large-range, and image-level context.

## Backbone and output head

The backbone extracts semantic features and typically uses an output stride chosen to balance detail and computation. DeepLabV3 often uses a modified ResNet or another CNN backbone with atrous operations in later stages. The ASPP output is passed to a classifier convolution that predicts class logits. These logits are upsampled to the input image size for pixel-wise prediction.

## DeepLabV3 versus DeepLabV3+

DeepLabV3 is based on backbone + ASPP + prediction head. DeepLabV3+ adds an explicit decoder that combines low-level backbone features with ASPP output to refine object boundaries. Do not describe a decoder in a DeepLabV3 implementation unless the code actually implements the V3+ design.

## Implementation note

The backbone, output stride, dilation rates, normalization, and ASPP channel widths vary. Confirm these values in `model.py`; the diagram describes the standard DeepLabV3 pipeline.
