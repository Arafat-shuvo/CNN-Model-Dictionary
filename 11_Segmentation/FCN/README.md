# Fully Convolutional Network (FCN) — Complete Architecture

FCN converts an image-classification CNN into a dense predictor. It removes fully connected classification layers and uses convolutional layers to retain spatial feature maps. Coarse deep predictions are upsampled and fused with shallower features to improve localization.

## FCN-32s architecture

```mermaid
flowchart TD
 I["Input image"] --> V["Convolutional backbone"]
 V --> C7["Coarse deep feature / 1×1 class score map"]
 C7 --> U32["Transposed convolution: upsample ×32"]
 U32 --> O32["Pixel-wise class score map"]
```

## FCN-16s architecture

```mermaid
flowchart TD
 I["Input image"] --> V["Convolutional backbone"]
 V --> C7["Deep score map: stride 32"]
 C7 --> U2["Upsample ×2"]
 V --> P4["Intermediate feature: stride 16 → 1×1 class scores"]
 U2 --> F["Element-wise score fusion"]
 P4 --> F
 F --> U16["Upsample ×16"]
 U16 --> O["Pixel-wise class score map"]
```

## FCN-8s architecture

```mermaid
flowchart TD
 I["Input image"] --> V["Convolutional backbone"]
 V --> D["Deep score: stride 32"]
 D --> U2["Upsample ×2"]
 V --> M["Intermediate score: stride 16"]
 U2 --> F16["Fuse stride-16 scores"]
 M --> F16
 F16 --> U2B["Upsample ×2"]
 V --> S["Shallow score: stride 8"]
 U2B --> F8["Fuse stride-8 scores"]
 S --> F8
 F8 --> U8["Upsample ×8"]
 U8 --> O["Pixel-wise class score map"]
```

## Backbone and score maps

A classification backbone such as VGG extracts feature maps while reducing spatial resolution. The final classifier layers are replaced with convolutional operations, often a 1×1 convolution that converts feature channels into per-class score maps. These score maps remain spatial, so each location has a class-score vector.

## Why skip fusion is needed

Deep feature maps have strong semantic information but are coarse because repeated pooling or strided convolution has reduced resolution. Shallow feature maps retain more precise location and boundary information but have weaker semantic meaning. FCN combines these signals by adding score maps at matching resolutions.

FCN-32s upsamples the deepest prediction directly to the input size. FCN-16s first combines the deep score with a stride-16 score before final upsampling. FCN-8s adds a further stride-8 fusion. The progressively finer fusion improves localization detail.

## Upsampling and output

Transposed convolution can learn how to upsample score maps. It is often initialized to perform bilinear interpolation, though it can then be trained. The final output contains one score map per class at the image resolution. Softmax across classes gives per-pixel class probabilities.

## Implementation note

FCN refers to a family of variants. The backbone, skip fusion levels, transposed-convolution settings, and output stride must be read from `model.py`; the diagram above distinguishes the standard 32s, 16s, and 8s designs.
