# CNN Architecture Families

CNN architectures are often best understood by the problem each design tries to solve. This page summarizes the major ideas represented in this repository.

## Early convolutional networks

### LeNet-5

LeNet-5 demonstrated that convolution, subsampling and dense classification layers could learn useful representations for handwritten characters. It is compact and useful for learning CNN fundamentals, but its capacity is limited for complex natural images.

### AlexNet

AlexNet showed the effectiveness of deeper CNNs for large-scale image classification. It popularized ReLU activations, dropout, data augmentation and GPU-based training. Its large fully connected layers make it parameter-heavy by modern standards.

### ZFNet

ZFNet refined the AlexNet design and used visualization of learned features to motivate changes to early filter sizes and strides. It is useful for understanding how feature visualization can guide architecture design.

## VGG: depth through repeated small filters

VGG networks use repeated 3×3 convolutions and periodic pooling. The design is straightforward and makes depth easy to study. The cost is substantial computation and, in classic configurations, a large dense classifier.

**Main idea:** increase representational depth with a consistent stack of small filters.

## Inception: parallel multi-scale processing

Inception modules process features through parallel branches, often using different kernel sizes and pooling. Their outputs are merged along the channel dimension. This lets the network capture patterns at multiple spatial scales.

**Main idea:** process several receptive-field sizes in parallel rather than choosing only one kernel size.

## ResNet: residual learning

A residual block learns a transformation F(x) and combines it with a shortcut:

`y = F(x) + x`

When dimensions differ, a projection shortcut can align the feature shapes. Residual connections help train deeper networks by providing a direct information and gradient path.

**Main idea:** learn a residual correction rather than forcing every block to reconstruct the full representation.

## DenseNet: feature reuse

DenseNet connects each layer to subsequent layers within a dense block. Later layers receive concatenated earlier feature maps. This encourages feature reuse and provides short paths through the network, although concatenation can increase memory consumption.

**Main idea:** make previously computed features directly available to later layers.

## EfficientNet: compound scaling

EfficientNet scales network depth, width and input resolution in a coordinated way. The aim is to balance model capacity and computational cost rather than increasing only one dimension.

**Main idea:** scale the model dimensions together using a systematic rule.

## MobileNet: efficient convolutions

MobileNet uses depthwise-separable convolution to reduce computation.

- **Depthwise convolution:** applies a spatial filter independently to each input channel.
- **Pointwise convolution:** uses 1×1 filters to mix information across channels.

Width and resolution multipliers can further control model size and compute.

**Main idea:** reduce expensive channel-spatial computation for mobile and edge devices.

## ResNeXt: cardinality

ResNeXt uses grouped transformations, often described as split-transform-merge. Cardinality — the number of groups or parallel transformations — becomes an important capacity dimension alongside depth and width.

**Main idea:** increase the number of parallel transformation paths efficiently.

## ConvNeXt: modernized CNN design

ConvNeXt revisits a pure convolutional network using design choices informed by contemporary vision architectures. Depending on the version, these include stage-wise design, depthwise convolutions, larger kernels, normalization and updated activation choices.

**Main idea:** modernize CNN building blocks and training design while retaining convolution as the core operation.

## ShuffleNet: channel shuffle

ShuffleNet uses grouped pointwise convolutions to reduce computation. Channel shuffle rearranges channels between groups so information can move across group boundaries.

**Main idea:** preserve cross-channel communication while using efficient grouped operations.

## Quick comparison

| Family | Central design idea | Common trade-off |
|---|---|---|
| LeNet / AlexNet / ZFNet | Early hierarchical convolution | Historically important; older design assumptions |
| VGG | Repeated small convolutions | Simple but computationally expensive |
| Inception | Parallel multi-scale branches | More complex module wiring |
| ResNet | Residual shortcuts | Deeper variants cost more compute |
| DenseNet | Dense feature concatenation | Memory use can grow |
| EfficientNet | Compound scaling | Configuration and scaling choices matter |
| MobileNet | Depthwise-separable convolution | Accuracy depends on width/resolution and task |
| ResNeXt | Grouped transformations | Group efficiency depends on hardware |
| ConvNeXt | Modern CNN design | Larger variants can be costly |
| ShuffleNet | Group convolution + channel shuffle | Compact capacity and implementation trade-offs |

> These are design-level comparisons, not benchmark rankings. Performance depends on implementation, data, training recipe, input resolution and hardware.

Continue with [Classification Architectures](Classification-Architectures.md).
