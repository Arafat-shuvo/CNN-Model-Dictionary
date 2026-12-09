# AlexNet — Complete Architecture

AlexNet is a deep CNN for large-scale image classification. It uses a convolutional feature extractor followed by a large fully connected classifier. Its original ImageNet design popularized ReLU, dropout, data augmentation, and GPU-trained deep CNNs.

## Architecture diagram

```mermaid
flowchart TD
 A["Input image: 227×227×3 (common paper convention)"] --> C1["Conv1: 96 filters, 11×11, stride 4"]
 C1 --> R1["ReLU"]
 R1 --> P1["LRN + MaxPool 3×3, stride 2"]
 P1 --> C2["Conv2: 256 filters, 5×5"]
 C2 --> R2["ReLU"]
 R2 --> P2["LRN + MaxPool 3×3, stride 2"]
 P2 --> C3["Conv3: 384 filters, 3×3"]
 C3 --> R3["ReLU"]
 R3 --> C4["Conv4: 384 filters, 3×3"]
 C4 --> R4["ReLU"]
 R4 --> C5["Conv5: 256 filters, 3×3"]
 C5 --> R5["ReLU"]
 R5 --> P5["MaxPool 3×3, stride 2"]
 P5 --> F["Flatten"]
 F --> FC1["FC: 4096 + ReLU + Dropout"]
 FC1 --> FC2["FC: 4096 + ReLU + Dropout"]
 FC2 --> OUT["FC: 1000 class logits"]
```

## Layer-by-layer explanation

**Input and first convolution.** The original network processes a colour image at approximately 227×227 (the paper's crop convention; common implementations use 224×224 with adjusted stem details). Conv1 uses 96 large 11×11 filters with stride 4. This quickly extracts broad colour and edge patterns while reducing spatial resolution.

**ReLU and first pooling.** ReLU replaces negative activations with zero, allowing efficient non-linear feature learning. Local response normalization (LRN) was used in the original network after selected layers; it normalizes a response relative to nearby channels. A 3×3 max-pool with stride 2 reduces feature-map size.

**Second convolution.** Conv2 uses 256 filters of size 5×5. The original implementation split channel connections across two GPUs; conceptually it learns richer combinations of the first-layer features. ReLU, LRN, and max-pooling follow.

**Third, fourth, and fifth convolutions.** Conv3 and Conv4 use 3×3 filters with 384 channels, while Conv5 uses 3×3 filters with 256 channels. These smaller kernels build increasingly complex patterns from earlier features. ReLU follows each convolution; the final convolutional stage is followed by max-pooling.

**Fully connected classifier.** The final feature tensor is flattened. Two dense layers with 4096 units each combine the spatial features. Dropout randomly disables a fraction of units during training to reduce co-adaptation and overfitting. The final dense layer produces one score per class (1000 for ImageNet).

## Data flow

Image → large-stride stem → progressively deeper 5×5/3×3 convolutions → spatial pooling → flatten → two large dense layers → class logits.

## Architectural reasoning

The large first filter and stride reduce image size quickly. Later 3×3 filters learn more detailed combinations. Pooling reduces spatial dimensions; fully connected layers aggregate the final representation globally. The dense classifier is parameter-heavy, which is one reason later architectures often replace it with global average pooling.

## Key details

- ReLU is used throughout the hidden network.
- Original AlexNet uses LRN after the first and second convolution stages.
- Dropout is applied to the large fully connected layers during training.
- Original training used image augmentation and GPU parallelism.
- Input crop size and exact feature-map dimensions vary among implementations.

## Implementation note

This is the canonical AlexNet design. Verify the actual input size, grouped-convolution setting, LRN usage, and classifier dimensions in this repository's `model.py`.
