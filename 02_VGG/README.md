# VGG Architectures

VGG networks study a simple idea: build a deep feature hierarchy by repeatedly stacking small 3×3 convolutions. Instead of using a complicated multi-branch block, VGG uses a regular sequence of convolution layers grouped into stages. Spatial resolution is reduced between stages, while the number of channels generally increases.

## Core VGG design

A typical VGG stage contains multiple 3×3 convolution layers, each followed by ReLU. A 3×3 kernel sees a small local neighborhood; stacking several such layers increases the effective receptive field while inserting additional non-linear transformations. After a stage, 2×2 max-pooling with stride 2 reduces height and width. Deeper stages therefore operate on smaller feature maps with more channels.

The original VGG classifier flattens the final feature tensor and applies large fully connected layers before the class output. This classifier is parameter-heavy. In modern transfer-learning pipelines, the classifier is often replaced by global average pooling and a task-specific head, but that is a modification rather than the original design.

**Typical flow:** Image → [3×3 Conv + ReLU] repeated within a stage → 2×2 MaxPool → deeper stage with more channels → final feature map → Fully Connected classifier.

## VGG11

VGG11 has a relatively short convolutional stack compared with VGG16 and VGG19. It follows the same staged design, but uses fewer convolution operations across the stages. It is useful for understanding the VGG pattern without the full depth of the larger variants.

## VGG16

VGG16 increases the number of convolution layers while retaining the same basic 3×3-convolution and max-pooling pattern. The repeated small filters create a deeper hierarchy of visual features. It is a widely used feature-extraction baseline, but the original dense classifier and high-resolution intermediate feature maps can make it memory- and computation-intensive.

## VGG19

VGG19 extends the same design with additional convolution layers. It can represent a deeper sequence of features, but it does not introduce a new block type, skip connection, or attention mechanism. Its main architectural change is simply the additional depth and associated computation.

## Architectural comparison

| Model | What changes in the stack | What stays the same | Practical architectural consequence |
|---|---|---|---|
| VGG11 | Fewer convolution layers | 3×3 convolutions, ReLU, pooling stages, dense head | Shallower feature hierarchy and lower cost within the VGG family |
| VGG16 | More convolution layers than VGG11 | Same regular stage structure | Deeper representation without changing the basic building block |
| VGG19 | Additional convolution layers beyond VGG16 | Same regular stage structure | Deepest of these variants, with increased compute and activation memory |

## Important concepts

Repeated 3×3 convolutions are the central VGG idea. Max-pooling changes spatial resolution; channel counts typically rise as resolution falls. Unlike ResNet, standard VGG does not use residual shortcuts. Unlike Inception, it does not process multiple kernel sizes in parallel. Unlike DenseNet, it does not concatenate features from all earlier layers.

**Repository note:** The current subfolders are VGG11, VGG16, and VGG19. Check each `model.py` for the exact classifier and layer configuration used in this repository.
