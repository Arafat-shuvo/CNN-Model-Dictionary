# VGG16 — Complete Architecture

VGG16 is a sequential 16-weight-layer CNN: thirteen convolutional layers followed by three fully connected layers. It builds deep visual representations by stacking 3×3 convolutions and inserting max-pooling between five stages.

## Architecture diagram

```mermaid
flowchart TD
 A["Input: 224×224×3"] --> S1["Stage 1: 64-channel Conv 3×3 × 2 + ReLU"]
 S1 --> P1["MaxPool 2×2"]
 P1 --> S2["Stage 2: 128-channel Conv 3×3 × 2 + ReLU"]
 S2 --> P2["MaxPool 2×2"]
 P2 --> S3["Stage 3: 256-channel Conv 3×3 × 3 + ReLU"]
 S3 --> P3["MaxPool 2×2"]
 P3 --> S4["Stage 4: 512-channel Conv 3×3 × 3 + ReLU"]
 S4 --> P4["MaxPool 2×2"]
 P4 --> S5["Stage 5: 512-channel Conv 3×3 × 3 + ReLU"]
 S5 --> P5["MaxPool 2×2"]
 P5 --> F["Flatten: 7×7×512"]
 F --> FC1["FC 4096 + ReLU + Dropout"]
 FC1 --> FC2["FC 4096 + ReLU + Dropout"]
 FC2 --> OUT["FC: class logits"]
```

## Layer-by-layer explanation

**Input.** The standard classification configuration receives a 224×224 RGB image.

**Stage 1.** Two 3×3 convolutions produce 64-channel feature maps. With stride 1 and padding 1, height and width remain 224. ReLU follows each convolution. The first max-pooling layer reduces the resolution to 112×112.

**Stage 2.** Two 3×3 convolutions increase the channels to 128. The next max-pooling layer reduces the spatial size to 56×56.

**Stage 3.** Three 3×3 convolutions produce 256 channels. These layers combine local edges and textures into more complex patterns. Pooling reduces the maps to 28×28.

**Stage 4.** Three 3×3 convolutions produce 512 channels. Pooling reduces the spatial size to 14×14.

**Stage 5.** Three further 3×3 convolutions maintain 512 channels. The final pooling layer reduces the map to 7×7.

**Fully connected classifier.** The 7×7×512 tensor is flattened. Two 4096-unit dense layers transform the extracted features, with ReLU and dropout in the original design. The final dense layer outputs class logits.

## Why stack 3×3 convolutions?

A stack of two 3×3 convolutions has a receptive field comparable to a 5×5 convolution; three 3×3 layers cover a 7×7 receptive field. Stacking them adds more non-linearities and can use parameters efficiently compared with one large filter. VGG's regular structure makes it easy to inspect and use as a feature extractor.

## Architecture characteristics

VGG16 has no skip connections. Information moves sequentially from one layer to the next. Pooling is the main downsampling operation, while channels increase from 64 to 512. The original fully connected head contains many parameters; modern transfer learning often replaces it with global average pooling and a smaller task-specific head.

## Implementation note

This is the canonical VGG16 layout. Check whether this repository uses the original dense classifier or a modified head, and whether BatchNorm has been added.
