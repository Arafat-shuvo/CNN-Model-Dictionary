# EfficientNet Family — Complete Architecture Guide

EfficientNet balances network depth, width, and input resolution using compound scaling. Its original B0–B7 family uses mobile inverted bottleneck convolution (MBConv) blocks, depthwise convolution, squeeze-and-excitation, and SiLU/Swish-style activation.

## MBConv block diagram

```mermaid
flowchart TD
 X["Input feature tensor"] --> EXP["1×1 Expansion Conv"]
 EXP --> BN1["BatchNorm + SiLU"]
 BN1 --> DW["Depthwise k×k Conv (spatial filtering)"]
 DW --> BN2["BatchNorm + SiLU"]
 BN2 --> SE["Squeeze-and-Excitation"]
 SE --> PROJ["1×1 Projection Conv"]
 PROJ --> BN3["BatchNorm"]
 X --> SK["Identity shortcut (when shape and stride allow)"]
 BN3 --> ADD["Residual addition"]
 SK --> ADD
 ADD --> Y["Output"]
```

## Squeeze-and-Excitation mechanism

```mermaid
flowchart LR
 F["Feature map"] --> GAP["Global average pooling"]
 GAP --> FC1["Reduce channels"]
 FC1 --> ACT["Non-linearity"]
 ACT --> FC2["Restore channel count"]
 FC2 --> SIG["Sigmoid channel weights"]
 SIG --> MUL["Scale original feature channels"]
 F --> MUL
 MUL --> O["Recalibrated features"]
```

The squeeze step summarizes each channel using global average pooling. The excitation step passes this summary through a small gating network and sigmoid to produce channel weights. Multiplying the original feature map by these weights lets the block emphasize useful channels and suppress less useful ones.

## EfficientNet-B0 network flow

```mermaid
flowchart TD
 I["Input image"] --> STEM["3×3 Stem Conv + BN + SiLU"]
 STEM --> S1["MBConv stages: repeated blocks, varying expansion and kernel"]
 S1 --> S2["Progressive downsampling and channel increase"]
 S2 --> S3["Further MBConv stages with SE"]
 S3 --> HEAD["1×1 Head Conv + BN + SiLU"]
 HEAD --> GAP["Global average pooling"]
 GAP --> DROP["Dropout"]
 DROP --> FC["Classifier"]
```

The stem creates the first feature maps. MBConv stages repeatedly expand channels, perform depthwise spatial filtering, recalibrate channels with SE, and project features back down. Some blocks downsample; others preserve spatial resolution and may use a residual shortcut. The head convolution expands the final representation before global pooling and classification.

## Compound scaling

EfficientNet does not scale only the number of layers. It coordinates depth (more blocks), width (more channels), and resolution (larger input images). B0 is the baseline configuration; B1 through B7 use progressively larger compound-scaled configurations. Larger variants need more compute and memory.

## Architectural comparison

| Component | Role |
|---|---|
| MBConv expansion | Temporarily increases channel capacity |
| Depthwise convolution | Performs spatial filtering per channel at lower cost |
| SE | Learns channel-wise feature importance |
| Pointwise projection | Mixes channels and returns to a compact representation |
| Compound scaling | Balances depth, width, and input resolution |

## Implementation note

EfficientNet-B0–B7 share the MBConv family idea but have different stage repeats, channels, kernels, and input resolutions. Check the exact variant and scaling configuration in `model.py`.
