# DenseUNet — Complete Architecture

DenseUNet combines U-Net-style multi-scale encoding and decoding with DenseNet-style dense connectivity. Each dense layer receives the concatenation of earlier feature maps in its dense block, encouraging feature reuse; the U-shaped path transfers high-resolution information to the decoder.

## Architecture diagram

```mermaid
flowchart TD
 I["Input image / volume"] --> S["Stem convolution"]
 S --> E1["Encoder dense block"]
 E1 --> T1["Transition: 1×1 Conv + downsample"]
 T1 --> E2["Encoder dense block"]
 E2 --> T2["Transition"]
 T2 --> E3["Encoder dense block"]
 E3 --> T3["Transition"]
 T3 --> B["Dense bottleneck"]
 B --> U3["Upsample"]
 E3 --> C3["Concatenate skip"]
 U3 --> C3
 C3 --> D3["Decoder convolution / dense block"]
 D3 --> U2["Upsample"]
 E2 --> C2["Concatenate skip"]
 U2 --> C2
 C2 --> D2["Decoder convolution / dense block"]
 D2 --> U1["Upsample"]
 E1 --> C1["Concatenate skip"]
 U1 --> C1
 C1 --> D1["Decoder convolution / dense block"]
 D1 --> OUT["1×1 Conv → segmentation logits"]
```

## Dense block internals

```mermaid
flowchart LR
 X0["Input x₀"] --> L1["Layer 1: BN + ReLU + Conv"]
 X0 --> CAT2["Concatenate"]
 L1 --> CAT2
 CAT2 --> L2["Layer 2: BN + ReLU + Conv"]
 X0 --> CAT3["Concatenate all earlier features"]
 L1 --> CAT3
 L2 --> CAT3
 CAT3 --> L3["Layer 3 ..."]
```

In a dense block, layer k receives the concatenation of the block input and all previous layer outputs. If each layer contributes a fixed growth rate of new channels, the channel count increases through the block. Bottleneck variants use a 1×1 convolution before a 3×3 convolution to control computation. Transition layers use 1×1 convolution to compress channels and pooling or strided operations to reduce spatial resolution.

## Encoder and bottleneck

The encoder uses dense blocks to build rich feature representations. After each block, a transition layer reduces spatial size and may compress channels. The bottleneck operates at the smallest resolution and contains dense feature reuse at the deepest level.

## Decoder and U-shaped skips

The decoder upsamples deep features and combines them with encoder features at matching resolutions. This U-Net-style skip connection restores spatial detail lost during downsampling. Decoder blocks then refine the fused representation; some DenseUNet variants use dense blocks in the decoder as well.

## Output

A final 1×1 convolution maps the decoder feature channels to segmentation classes. The output is a dense per-pixel or per-voxel prediction depending on whether the model is 2D or 3D.

## Important variant warning

“DenseUNet” refers to multiple architectures in the literature. Some use dense blocks only in the encoder; others use them in both paths, and some add transition compression or modality-specific branches. The diagram shows a common U-shaped dense-connectivity design, not a universal specification.

## Implementation note

Check `model.py` for dense block depth, growth rate, bottleneck design, transition compression, dimensionality, and skip-fusion method.
