# 2D U-Net for Medical Image Segmentation

2D U-Net applies the U-shaped encoder–decoder design to individual medical image slices. It learns in-plane anatomical features and combines deep context with fine localization through skip connections.

## Architecture diagram

```mermaid
flowchart TD
 I["2D slice: H×W×modalities"] --> E1["Encoder block: 2×(3×3 Conv + Norm + ReLU), 64"]
 E1 --> P1["2×2 Pool"]
 P1 --> E2["Encoder block, 128"]
 E2 --> P2["2×2 Pool"]
 P2 --> E3["Encoder block, 256"]
 E3 --> P3["2×2 Pool"]
 P3 --> E4["Encoder block, 512"]
 E4 --> P4["2×2 Pool"]
 P4 --> B["Bottleneck block, 1024"]
 B --> U4["2×2 up-convolution"]
 E4 --> S4["Concatenate skip"]
 U4 --> S4
 S4 --> D4["Decoder block, 512"]
 D4 --> U3["Upsample"]
 E3 --> S3["Concatenate skip"]
 U3 --> S3
 S3 --> D3["Decoder block, 256"]
 D3 --> U2["Upsample"]
 E2 --> S2["Concatenate skip"]
 U2 --> S2
 S2 --> D2["Decoder block, 128"]
 D2 --> U1["Upsample"]
 E1 --> S1["Concatenate skip"]
 U1 --> S1
 S1 --> D1["Decoder block, 64"]
 D1 --> OUT["1×1 Conv: class logits per pixel"]
```

## Input representation

The input tensor is usually `[batch, channels, height, width]`. For a single-modality scan, channels may be one. Multi-modal MRI can stack modalities such as T1, T1ce, T2, and FLAIR as input channels, provided the modality order and preprocessing are consistent.

## Encoder

Each block applies two 2D convolutions, commonly 3×3, with normalization and ReLU. The first stages learn edges, tissue boundaries, and local texture. Deeper stages combine these into anatomical structures. Pooling halves height and width, while channel count increases to preserve representational capacity.

## Bottleneck

The bottleneck operates at the smallest in-plane resolution. Its receptive field covers a larger portion of the slice, helping the network distinguish structures using context rather than isolated pixels.

## Decoder and skip connections

The decoder upsamples the feature map and concatenates it with the encoder feature map from the same resolution. The skip carries precise boundaries and small structures that may have been lost during pooling. Convolution blocks fuse the shallow localization signal with deep semantic context.

## Output

A 1×1 convolution maps decoder channels to the required classes. Binary segmentation may use one logit channel with sigmoid; multi-class segmentation generally uses one channel per class and softmax across channels. Training commonly uses Dice, cross-entropy, or a combination to address class imbalance.

## 2D limitation

Each slice is processed independently unless adjacent slices are deliberately stacked or another context mechanism is added. The model therefore does not inherently learn continuity through the volume axis. Patient-level data splitting is essential to prevent slices from the same patient leaking across train and test sets.

## Implementation note

Channel schedule, number of pooling stages, normalization, and input modalities depend on the implementation. This is the common 2D U-Net pattern, not a claim about the exact code configuration.
