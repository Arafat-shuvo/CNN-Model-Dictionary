# MobileNet Family — Complete Architecture Guide

MobileNet models target efficient inference on mobile and embedded devices. Their central building blocks reduce the cost of convolution by separating spatial filtering from channel mixing. The family evolves from depthwise separable convolution (V1) to inverted residuals and linear bottlenecks (V2), then hardware-aware blocks with selected squeeze-and-excitation (V3).

## MobileNetV1 block

```mermaid
flowchart LR
 X["Input"] --> DW["Depthwise k×k Conv: one spatial filter per channel"]
 DW --> B1["BatchNorm + ReLU"]
 B1 --> PW["Pointwise 1×1 Conv: mix channels"]
 PW --> B2["BatchNorm + ReLU"]
 B2 --> Y["Output"]
```

A standard convolution performs spatial filtering and channel mixing together. V1 splits the operation: depthwise convolution filters each channel independently; pointwise 1×1 convolution combines channels. This can reduce multiply-add operations substantially.

## MobileNetV2 inverted residual block

```mermaid
flowchart TD
 X["Narrow input"] --> EXP["1×1 Expansion Conv"]
 EXP --> A1["BatchNorm + ReLU6"]
 A1 --> DW["3×3 Depthwise Conv (stride 1 or 2)"]
 DW --> A2["BatchNorm + ReLU6"]
 A2 --> PROJ["1×1 Linear Projection"]
 PROJ --> BN["BatchNorm (no activation at narrow output)"]
 X --> SK["Identity shortcut if stride=1 and channels match"]
 BN --> ADD["Add shortcut when valid"]
 SK --> ADD
 ADD --> Y["Narrow output"]
```

V2 first expands a compact input into a wider hidden representation. Depthwise convolution performs spatial processing in that expanded space. A final 1×1 linear projection compresses the channels back to a narrow output. The absence of a non-linearity after this narrow projection is the linear bottleneck: it helps avoid destroying information in a low-dimensional representation. A residual shortcut is used when input and output shapes match and stride is one.

## MobileNetV3 block

```mermaid
flowchart TD
 X["Input"] --> EXP["Optional 1×1 expansion"]
 EXP --> DW["Depthwise convolution"]
 DW --> ACT["ReLU or h-swish"]
 ACT --> SE["Optional Squeeze-and-Excitation"]
 SE --> PROJ["1×1 linear projection"]
 PROJ --> ADD["Optional residual shortcut"]
 X --> ADD
 ADD --> Y["Output"]
```

V3 combines selected inverted-residual configurations with hardware-aware architecture search, optional SE channel recalibration, and efficient activations such as h-swish. V3-Large has a higher-capacity stage layout; V3-Small is configured for tighter compute and memory budgets.

## Full network pattern

A MobileNet network begins with a standard convolution stem. It then stacks depthwise-separable or inverted-residual blocks, progressively changing spatial resolution and channel width. A final pointwise convolution expands the representation, followed by global average pooling and a compact classifier.

## Family comparison

| Version | Main block | Architectural focus |
|---|---|---|
| MobileNetV1 | Depthwise + pointwise convolution | Straightforward factorization of standard convolution |
| MobileNetV2 | Inverted residual + linear bottleneck | Expand, spatially filter, then compress |
| MobileNetV3 | Refined inverted residual with optional SE | Hardware-aware efficiency and improved channel/activation design |

## Implementation note

The folder contains one family-level implementation. Confirm whether it implements V1, V2, V3-Large, or V3-Small; do not infer the version from the folder name alone.
