# U-Net — Complete Architecture

U-Net is an encoder–decoder network for pixel-wise segmentation. The encoder learns context by repeatedly reducing spatial resolution; the decoder restores resolution and combines high-level features with fine-grained encoder features through skip connections.

## Architecture diagram

```mermaid
flowchart TD
 I["Input image H×W×C"] --> E1["Encoder 1: two 3×3 Conv + ReLU; 64 channels"]
 E1 --> P1["2×2 MaxPool"]
 P1 --> E2["Encoder 2: two 3×3 Conv + ReLU; 128"]
 E2 --> P2["2×2 MaxPool"]
 P2 --> E3["Encoder 3: two 3×3 Conv + ReLU; 256"]
 E3 --> P3["2×2 MaxPool"]
 P3 --> E4["Encoder 4: two 3×3 Conv + ReLU; 512"]
 E4 --> P4["2×2 MaxPool"]
 P4 --> B["Bottleneck: two 3×3 Conv + ReLU; 1024"]
 B --> U4["Upsample / 2×2 transposed Conv"]
 E4 --> C4["Concatenate skip"]
 U4 --> C4
 C4 --> D4["Decoder: two 3×3 Conv + ReLU; 512"]
 D4 --> U3["Upsample"]
 E3 --> C3["Concatenate skip"]
 U3 --> C3
 C3 --> D3["Decoder: two 3×3 Conv + ReLU; 256"]
 D3 --> U2["Upsample"]
 E2 --> C2["Concatenate skip"]
 U2 --> C2
 C2 --> D2["Decoder: two 3×3 Conv + ReLU; 128"]
 D2 --> U1["Upsample"]
 E1 --> C1["Concatenate skip"]
 U1 --> C1
 C1 --> D1["Decoder: two 3×3 Conv + ReLU; 64"]
 D1 --> OUT["1×1 Conv → class logits / mask"]
```

## Encoder: understanding the image

Each encoder block typically applies two 3×3 convolutions with ReLU. The first block extracts low-level edges and textures. Later blocks combine these into larger structures and semantic features. A 2×2 max-pooling operation halves height and width between blocks while channel count increases. This expands the receptive field and makes deeper features more context-aware.

## Bottleneck

The bottom block has the smallest spatial resolution and the largest channel width. It contains two convolutional transformations. Because it sees a large portion of the input through the preceding downsampling path, it encodes global-ish context but has limited fine spatial detail.

## Decoder: recovering localization

Each decoder stage upsamples the previous feature map, commonly with a 2×2 transposed convolution that halves channels while doubling height and width. The upsampled tensor is concatenated with the encoder tensor from the same resolution. The encoder skip restores details that pooling may have removed. Two 3×3 convolutions then fuse the coarse semantic representation and fine spatial information.

## Output head

A 1×1 convolution maps the final feature channels to the required number of segmentation classes. For binary segmentation this may be one logit channel; for multi-class segmentation it is usually one logit channel per class. Sigmoid or softmax is applied according to the loss and inference setup.

## Shape example

For a 256×256 input with four downsampling operations, spatial sizes follow 256 → 128 → 64 → 32 → 16 at the bottleneck, then return through 32 → 64 → 128 → 256. Exact channel counts and padding vary by implementation.

## Why the U shape matters

The encoder captures context but loses spatial detail as it downsamples. The decoder restores resolution. Skip concatenation joins semantic information from deep layers with precise localization from shallow layers, making U-Net effective for boundaries and small structures.

## Implementation note

Canonical U-Net diagrams often use valid convolutions and cropped skip tensors; modern implementations commonly use same padding. Check `model.py` for padding, upsampling method, channel schedule, and output activation.
