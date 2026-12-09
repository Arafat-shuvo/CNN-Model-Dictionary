# LeNet-5 — Complete Architecture

LeNet-5 is an early convolutional neural network designed for handwritten digit recognition. It accepts a small grayscale image and gradually converts local pixel patterns into higher-level shape features before classification.

## Architecture diagram

```mermaid
flowchart TD
 A["Input: 32×32×1 grayscale"] --> C1["C1: Conv 5×5, 6 maps"]
 C1 --> S2["S2: Trainable subsampling / average pooling"]
 S2 --> C3["C3: Conv 5×5, 16 maps"]
 C3 --> S4["S4: Subsampling / average pooling"]
 S4 --> C5["C5: Conv 5×5, 120 maps"]
 C5 --> F6["F6: Fully connected, 84 units"]
 F6 --> OUT["Output: 10 classes"]
```

## Layer-by-layer explanation

**Input — 32×32×1.** The original network expects a 32×32 grayscale image. A 28×28 digit image is commonly padded to this size. The single channel represents intensity rather than RGB colour.

**C1 — convolution.** Six 5×5 filters slide across the image. With valid padding and stride one, the feature maps become 28×28×6. Each filter learns a local pattern such as an edge, stroke, or curve. The original formulation used a tanh activation.

**S2 — subsampling.** Each feature map is reduced from 28×28 to 14×14. Original LeNet-5 used trainable subsampling (a local average followed by a learned scale and bias), rather than the fixed max-pooling most modern CNNs use. This reduces spatial detail while retaining dominant local information.

**C3 — convolution.** Sixteen 5×5 filters operate on the 14×14 maps, producing 10×10×16. In the original paper, C3 used a partial connection table: not every output map connected to every S2 map. This reduced parameters and encouraged different feature combinations. Many modern reproductions simplify this to a fully connected channel convolution.

**S4 — subsampling.** The 10×10 maps are reduced to 5×5×16. The network now represents larger portions of the digit with fewer spatial positions.

**C5 — convolution.** 120 filters of size 5×5 cover the complete 5×5 input maps. The output is 1×1×120. Because each filter spans the entire preceding spatial map, this layer behaves like a fully connected transformation over the previous features while retaining convolutional form.

**F6 — dense layer.** The 120 features are transformed into 84 learned activations. This combines the detected strokes and shapes into a compact representation useful for distinguishing digits.

**Output.** The original design used a Euclidean/RBF-style output interpretation for its ten classes. Modern implementations commonly use a linear layer with ten logits and train with cross-entropy.

## End-to-end tensor flow

`32×32×1 → 28×28×6 → 14×14×6 → 10×10×16 → 5×5×16 → 1×1×120 → 84 → 10`

The spatial dimensions above assume valid 5×5 convolutions and 2×2 subsampling. Padding, activation, and output-head details can differ in modern implementations.

## Why the architecture works

The first convolution learns small stroke detectors. The next convolution combines them into curves and junctions. Subsampling makes the representation less sensitive to small shifts in the input. The dense layers then use the learned shape representation to choose a digit class.

## Key architectural characteristics

- Small, shallow network with two main convolution stages followed by a convolutional feature-combination stage.
- Original trainable average subsampling rather than modern fixed max-pooling.
- Partial channel connectivity in the original C3 layer.
- Designed for small grayscale character images, not high-resolution natural images.

## Implementation note

This README describes canonical LeNet-5. Check `model.py` for the exact padding, activation, pooling, and classifier used in this repository.
