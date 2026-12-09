# ConvNeXt Family — Complete Architecture Guide

ConvNeXt is a modernized convolutional network that borrows several design ideas associated with vision transformers while retaining convolution as its core operation. It uses a hierarchical four-stage backbone and a large-kernel depthwise convolution block with pointwise channel mixing.

## ConvNeXt block diagram

```mermaid
flowchart TD
 X["Input feature tensor"] --> DW["7×7 Depthwise Conv"]
 DW --> LN["LayerNorm"]
 LN --> EXP["Pointwise channel expansion (typically 4×)"]
 EXP --> GELU["GELU activation"]
 GELU --> PROJ["Pointwise channel projection"]
 PROJ --> LS["Layer scale (when configured)"]
 LS --> SD["Stochastic depth (training)"]
 X --> SK["Identity shortcut"]
 SD --> ADD["Residual addition"]
 SK --> ADD
 ADD --> Y["Output feature tensor"]
```

## Why depthwise 7×7 convolution?

The depthwise operation applies one spatial filter per channel. A 7×7 kernel provides a larger local receptive field than the 3×3 filters common in earlier CNNs, without mixing channels during spatial filtering. The pointwise expansion and projection then mix channel information. This division makes the block efficient while retaining a broad spatial context.

## LayerNorm and channel MLP

After the depthwise convolution, LayerNorm normalizes the channel representation. A pointwise linear transformation expands the channel dimension, GELU introduces non-linearity, and another pointwise transformation projects back to the original width. This is structurally similar to the channel-mixing MLP inside a transformer block, but spatial mixing is performed by convolution rather than self-attention.

## Full ConvNeXt network flow

```mermaid
flowchart TD
 I["Input image"] --> STEM["Patchify stem: 4×4 Conv, stride 4"]
 STEM --> S1["Stage 1: repeated ConvNeXt blocks"]
 S1 --> D1["LayerNorm + 2×2 downsampling Conv"]
 D1 --> S2["Stage 2: repeated ConvNeXt blocks"]
 S2 --> D2["LayerNorm + 2×2 downsampling Conv"]
 D2 --> S3["Stage 3: repeated ConvNeXt blocks"]
 S3 --> D3["LayerNorm + 2×2 downsampling Conv"]
 D3 --> S4["Stage 4: repeated ConvNeXt blocks"]
 S4 --> N["Final LayerNorm"]
 N --> GAP["Global average pooling"]
 GAP --> FC["Classifier head"]
```

The stem reduces input resolution using a 4×4 stride-4 convolution. Each stage repeats ConvNeXt blocks at a fixed resolution. Between stages, a normalization and downsampling convolution reduce height and width while increasing channel dimensions. The final feature map is globally pooled and classified.

## Model sizes

ConvNeXt-Tiny, Small, Base, and Large share the same block family but use different stage depths and channel widths. Larger configurations increase representational capacity and computational requirements. The exact block counts and channel dimensions are configuration-specific.

## ConvNeXt versus Vision Transformer

A Vision Transformer mixes spatial tokens using self-attention. ConvNeXt uses depthwise convolution for spatial mixing and pointwise transformations for channel mixing. It is a CNN with a modernized design, not a transformer.

## Implementation note

Verify the stage depths, channels, stem, LayerNorm layout, layer-scale initialization, and stochastic-depth rate in `model.py`.
