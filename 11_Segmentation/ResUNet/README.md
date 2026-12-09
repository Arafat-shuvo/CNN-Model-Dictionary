# ResUNet — Complete Architecture

ResUNet combines a U-Net encoder–decoder with residual convolution blocks. The U-shaped path captures multi-scale context and recovers spatial resolution; residual additions change how features are transformed inside the blocks.

## Architecture diagram

```mermaid
flowchart TD
 I["Input image"] --> E1["Residual encoder block: 64"]
 E1 --> P1["Downsample"]
 P1 --> E2["Residual encoder block: 128"]
 E2 --> P2["Downsample"]
 P2 --> E3["Residual encoder block: 256"]
 E3 --> P3["Downsample"]
 P3 --> E4["Residual encoder block: 512"]
 E4 --> P4["Downsample"]
 P4 --> B["Residual bottleneck: 1024"]
 B --> U4["Upsample"]
 E4 --> C4["Concatenate encoder skip"]
 U4 --> C4
 C4 --> D4["Residual decoder block: 512"]
 D4 --> U3["Upsample"]
 E3 --> C3["Concatenate encoder skip"]
 U3 --> C3
 C3 --> D3["Residual decoder block: 256"]
 D3 --> U2["Upsample"]
 E2 --> C2["Concatenate encoder skip"]
 U2 --> C2
 C2 --> D2["Residual decoder block: 128"]
 D2 --> U1["Upsample"]
 E1 --> C1["Concatenate encoder skip"]
 U1 --> C1
 C1 --> D1["Residual decoder block: 64"]
 D1 --> OUT["1×1 Conv → segmentation logits"]
```

## Residual block

```mermaid
flowchart LR
 X["Input x"] --> C1["3×3 Conv + Norm + ReLU"]
 C1 --> C2["3×3 Conv + Norm"]
 X --> PROJ["Identity or 1×1 projection"]
 C2 --> ADD["Element-wise addition"]
 PROJ --> ADD
 ADD --> ACT["ReLU"]
```

A residual block learns a transformation F(x) and adds the input: y = ReLU(F(x) + x). If channel count or spatial resolution changes, a projection shortcut aligns the shapes. This direct path supports gradient flow and lets the block refine rather than completely replace its input representation.

## Encoder

The encoder applies residual blocks at progressively smaller resolutions. Downsampling may use max-pooling or strided convolution, depending on the implementation. Channel width usually increases at deeper stages, allowing the network to represent more complex patterns.

## Bottleneck

The bottleneck sits at the lowest resolution and largest channel width. It gathers broad contextual information before decoding. Residual blocks allow multiple transformations at this deep level.

## Decoder and skip fusion

The decoder upsamples a deep feature map, concatenates it with the corresponding encoder feature map, and applies a residual refinement block. The skip connection restores localization information; the residual shortcut inside the decoder block improves feature and gradient flow. These are two different connections: U-Net-style skip fusion between scales and ResNet-style addition inside a block.

## Output

A 1×1 convolution maps the final feature channels to class logits at the target spatial resolution. Binary or multi-class activation is applied according to the loss and inference pipeline.

## Implementation note

“ResUNet” has multiple published variants. Some use residual units with pre-activation, some use different downsampling, and some add attention or recurrent blocks. The diagram describes a common residual U-shaped pattern; confirm exact details in `model.py`.
