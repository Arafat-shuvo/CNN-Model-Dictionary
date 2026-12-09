# Classification Architectures

Image classification assigns one or more labels to an image. A classification CNN usually contains a feature extractor followed by a task-specific classification head.

## Typical classification pipeline

`Image → convolutional stages → feature representation → global pooling / flattening → classifier → logits`

For mutually exclusive classes, softmax can convert logits to class probabilities. During training, cross-entropy is commonly applied directly to logits.

## Models in this repository

| Model | Main architecture idea | Useful learning point |
|---|---|---|
| LeNet-5 | Compact convolution and subsampling | CNN building blocks |
| AlexNet | Deep convolutional feature extractor and dense head | ReLU, dropout and large-scale CNN training |
| ZFNet | AlexNet refinement | Feature visualization and early-layer design |
| VGG11 / VGG16 / VGG19 | Repeated 3×3 convolutions | Effect of depth and regular stacking |
| ResNet18 / 34 | Basic residual blocks | Shortcut connections |
| ResNet50 / 101 | Bottleneck residual blocks | Efficient depth scaling |
| Inception | Parallel multi-scale branches | Multi-scale feature extraction |
| DenseNet | Dense layer connectivity | Feature reuse |
| EfficientNet | Compound scaling | Accuracy/efficiency scaling |
| MobileNet | Depthwise-separable convolution | Low-compute inference |
| ResNeXt | Grouped transformations | Cardinality |
| ConvNeXt | Modernized convolutional stages | Contemporary CNN design |
| ShuffleNet | Grouped pointwise convolution and channel shuffle | Lightweight channel mixing |

## Classification head

A common modern head uses global average pooling to convert each channel's spatial feature map into one value. A linear layer then maps the pooled vector to class logits.

Classic networks such as AlexNet and VGG use large fully connected layers. Modern designs often prefer global pooling to reduce parameter count.

## How to compare classification models fairly

Keep the following consistent wherever possible:

- Dataset version and train/validation/test split.
- Input resolution and normalization.
- Augmentation policy.
- Pretrained weights versus random initialization.
- Optimizer, learning-rate schedule, batch size and training duration.
- Checkpoint-selection rule and random seeds.

Report accuracy alongside macro-F1 and per-class precision/recall when class imbalance or unequal class importance exists. A confusion matrix helps reveal which classes are confused.

For efficiency comparisons, report parameter count, FLOPs or MACs, inference latency, peak memory, input size and hardware. Do not compare latency measured on different hardware as if it were directly equivalent.

## Transfer learning

A pretrained backbone can provide useful visual features when the target dataset is small. Common strategies include:

- Freeze the backbone and train a new classification head.
- Unfreeze later stages and fine-tune them.
- Fine-tune the full network with a smaller learning rate.

Document the source checkpoint and preprocessing expected by that checkpoint.

## Model selection

Choose a baseline that fits the data and compute budget. A ResNet18 or MobileNet can be a useful compact baseline; ResNet50 or ConvNeXt can provide stronger modern comparisons. This is a starting point, not a universal ranking.

Next: [Training and Evaluation](Training-and-Evaluation.md).
