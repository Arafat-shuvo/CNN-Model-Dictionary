# Attention U-Net — Complete Architecture

Attention U-Net keeps the U-shaped encoder–decoder of U-Net but places an attention gate on each skip connection. The gate uses decoder context to decide which spatial regions of an encoder feature map should be passed to the decoder.

## Architecture diagram

```mermaid
flowchart TD
 I["Input image"] --> E1["Encoder block 1"]
 E1 --> P1["Downsample"]
 P1 --> E2["Encoder block 2"]
 E2 --> P2["Downsample"]
 P2 --> E3["Encoder block 3"]
 E3 --> P3["Downsample"]
 P3 --> E4["Encoder block 4"]
 E4 --> P4["Downsample"]
 P4 --> B["Bottleneck"]
 B --> U4["Upsample decoder feature g"]
 E4 --> AG4["Attention Gate"]
 U4 --> AG4
 AG4 --> CAT4["Concatenate gated skip + decoder"]
 CAT4 --> D4["Decoder block 4"]
 D4 --> U3["Upsample"]
 E3 --> AG3["Attention Gate"]
 U3 --> AG3
 AG3 --> CAT3["Concatenate"]
 CAT3 --> D3["Decoder block 3"]
 D3 --> U2["Upsample"]
 E2 --> AG2["Attention Gate"]
 U2 --> AG2
 AG2 --> CAT2["Concatenate"]
 CAT2 --> D2["Decoder block 2"]
 D2 --> U1["Upsample"]
 E1 --> AG1["Attention Gate"]
 U1 --> AG1
 AG1 --> CAT1["Concatenate"]
 CAT1 --> D1["Decoder block 1"]
 D1 --> OUT["1×1 Conv → segmentation logits"]
```

## Attention gate internals

```mermaid
flowchart LR
 X["Encoder skip x"] --> TH["1×1 projection θ(x)"]
 G["Decoder gating signal g"] --> PHI["1×1 projection φ(g)"]
 TH --> SUM["Add projected features"]
 PHI --> SUM
 SUM --> RELU["ReLU"]
 RELU --> PSI["1×1 Conv + Sigmoid"]
 PSI --> ALPHA["Attention coefficient α"]
 X --> MUL["Element-wise multiply"]
 ALPHA --> MUL
 MUL --> Y["Filtered skip feature"]
```

The encoder feature x contains high-resolution detail but may include irrelevant background responses. The decoder gating signal g contains coarser semantic context. Both are projected to compatible feature spaces, added, and passed through a non-linearity. A small projection and sigmoid produce attention coefficients between zero and one. These coefficients weight the encoder feature spatially before it is concatenated with the decoder feature.

## Encoder and decoder

The encoder uses repeated convolution blocks and downsampling to learn multi-scale context. The bottleneck represents the deepest features. The decoder upsamples the feature maps and combines them with the gated encoder skips. Convolution blocks refine the merged features at each resolution. The final 1×1 convolution produces per-pixel class logits.

## Why attention is used

A conventional U-Net concatenates every encoder skip feature unchanged. Attention U-Net learns a spatial mask so the decoder receives stronger responses from relevant structures and weaker responses from unrelated regions. This can be useful when targets are small or occupy only a small part of the image.

## Implementation note

Attention gate channel dimensions, gating projections, and upsampling details vary by implementation. Check the repository's `model.py` for exact block definitions.
