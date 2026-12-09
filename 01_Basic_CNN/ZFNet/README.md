# ZFNet — Complete Architecture

ZFNet (Zeiler–Fergus Network) is an AlexNet-style CNN whose important architectural change is the first convolutional layer. It uses a smaller first-layer kernel and a smaller stride than AlexNet, preserving more spatial detail before the network performs further downsampling.

## Architecture diagram

```mermaid
flowchart TD
 A["Input image: 224×224×3 (typical implementation)"] --> C1["Conv1: 96 filters, 7×7, stride 2"]
 C1 --> R1["ReLU"]
 R1 --> P1["MaxPool + LRN"]
 P1 --> C2["Conv2: 256 filters, 5×5"]
 C2 --> R2["ReLU"]
 R2 --> P2["MaxPool + LRN"]
 P2 --> C3["Conv3: 384 filters, 3×3"]
 C3 --> R3["ReLU"]
 R3 --> C4["Conv4: 384 filters, 3×3"]
 C4 --> R4["ReLU"]
 R4 --> C5["Conv5: 256 filters, 3×3"]
 C5 --> R5["ReLU"]
 R5 --> P5["MaxPool"]
 P5 --> F["Flatten"]
 F --> FC1["FC 4096 + ReLU + Dropout"]
 FC1 --> FC2["FC 4096 + ReLU + Dropout"]
 FC2 --> OUT["Class logits"]
```

## Layer-by-layer explanation

**Input.** A resized RGB image is passed to the network. Exact crop size differs across implementations; the original ZFNet follows the AlexNet-era ImageNet pipeline.

**Conv1 — 7×7, stride 2.** The first stage uses 96 filters with a 7×7 receptive field and stride 2. Compared with AlexNet's 11×11, stride-4 stem, this samples the image more densely. More local detail survives into the next stage, improving the representation of edges, corners, and fine structures.

**ReLU, pooling, and normalization.** ReLU introduces non-linearity. Max-pooling reduces spatial resolution after the first convolution. The original design also uses local response normalization around early stages, following the AlexNet family pattern.

**Conv2 — 5×5.** The second stage uses 256 filters to combine first-stage patterns into more informative local structures. Pooling and normalization reduce the feature-map size before deeper processing.

**Conv3–Conv5 — 3×3.** Three successive convolutional stages use 384, 384, and 256 filters. These smaller kernels build more abstract features from the preceding maps. ReLU follows each convolution, and a final pooling operation reduces the spatial dimensions.

**Classifier.** The feature tensor is flattened and passed through two 4096-unit fully connected layers. Dropout is used during training. The final layer maps the representation to the target classes.

## What makes ZFNet distinctive

ZFNet retains the general AlexNet pipeline—convolutional feature extraction, pooling, and dense classification—but changes the early sampling strategy. A smaller kernel and stride preserve more spatial information. The work is also known for deconvolutional visualization, which helped researchers inspect what intermediate feature maps represented and diagnose excessive information loss.

## Data flow

RGB image → 7×7/stride-2 stem → pooling → 5×5 convolution → pooling → three 3×3 convolution stages → pooling → dense classifier → class scores.

## Important qualification

ZFNet is not a completely separate block family like Inception or ResNet. It is an AlexNet refinement. Published implementations can differ in input crop size, padding, and exact pooling dimensions.

## Implementation note

Check this repository's `model.py` for the actual kernel sizes, strides, padding, and fully connected dimensions.
