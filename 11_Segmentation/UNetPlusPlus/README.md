# U-Net++ — Complete Architecture

U-Net++ (Nested U-Net) extends U-Net by redesigning the skip pathways. Rather than connecting an encoder stage directly to one decoder stage, it inserts nested convolution nodes that progressively transform features at each resolution before fusion.

## Architecture diagram

```mermaid
flowchart TD
 X00["X⁰₀: Encoder level 0"] --> X10["X¹₀: Encoder level 1"]
 X10 --> X20["X²₀: Encoder level 2"]
 X20 --> X30["X³₀: Encoder level 3"]
 X30 --> X40["X⁴₀: Bottleneck"]
 X00 --> X01["X⁰₁: Conv([X⁰₀, Up(X¹₀)])"]
 X10 --> X11["X¹₁: Conv([X¹₀, Up(X²₀)])"]
 X20 --> X21["X²₁: Conv([X²₀, Up(X³₀)])"]
 X30 --> X31["X³₁: Conv([X³₀, Up(X⁴₀)])"]
 X01 --> X02["X⁰₂: Conv([X⁰₀, X⁰₁, Up(X¹₁)])"]
 X11 --> X02
 X21 --> X12["X¹₂: Conv([X¹₀, X¹₁, Up(X²₁)])"]
 X31 --> X12
 X02 --> X03["X⁰₃: Conv([X⁰₀, X⁰₁, X⁰₂, Up(X¹₂)])"]
 X12 --> X03
 X03 --> X04["X⁰₄: Conv([X⁰₀, X⁰₁, X⁰₂, X⁰₃, Up(X¹₃)])"]
 X03 --> O["Deep-supervision output heads (variant-dependent)"]
 X04 --> O
```

## Understanding the nested nodes

The notation Xⁱⱼ identifies a node at encoder depth i and decoder/nesting stage j. Xⁱ₀ nodes form the encoder. A later node at the same resolution receives the original encoder feature, all earlier nodes at that resolution, and an upsampled feature from the next deeper level. These tensors are concatenated channel-wise and passed through a convolution block.

For example, X⁰₁ combines the original full-resolution encoder feature X⁰₀ with an upsampled X¹₀ feature. X⁰₂ combines X⁰₀, X⁰₁, and an upsampled X¹₁. As the nesting index increases, the skip path becomes progressively richer and more refined.

## Encoder and decoder operations

The encoder is U-Net-like: convolution blocks extract features and pooling reduces spatial resolution while channels generally increase. The nested decoder nodes upsample deeper features to the target resolution, concatenate them with the set of same-resolution features, and apply convolution blocks. The final full-resolution node produces segmentation logits.

## Deep supervision

Many U-Net++ implementations attach segmentation heads to multiple intermediate full-resolution nodes. During training, these heads provide direct loss signals to different decoder depths. In inference, the implementation may select one head or combine predictions. Deep supervision is a configuration choice, not a requirement of every implementation.

## How it differs from U-Net

U-Net has one direct encoder-to-decoder skip at each resolution. U-Net++ inserts intermediate convolution nodes and concatenates multiple same-resolution features, making the skip pathway nested and more computationally involved. The aim is to better align semantic levels between encoder and decoder features before fusion.

## Implementation note

The exact number of nesting columns, channel widths, deep-supervision heads, and inference aggregation differ among U-Net++ variants. Read `model.py` to identify the implemented topology.
