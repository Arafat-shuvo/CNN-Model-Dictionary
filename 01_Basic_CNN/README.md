# Basic CNN Architectures

This section explains the progression from early compact convolutional networks to deeper image-classification models. The key architectural story is how convolution, pooling, activation, and classifier design evolved.

## LeNet-5

LeNet-5 is a compact, task-oriented CNN originally designed for handwritten character recognition. Its feature extractor alternates convolution and subsampling stages: an input image is processed by a convolutional layer, reduced by average pooling/subsampling, passed through another convolutional stage, and reduced again. The resulting feature maps are flattened and passed to fully connected layers for classification.

The early design uses relatively small feature maps and a small number of channels. Its subsampling layers were trainable in the original formulation, unlike the fixed pooling operations commonly used in modern CNNs. The network learns simple visual patterns first, then combines them into more complex digit or character features. Its small size makes the flow easy to understand, but the limited depth and capacity restrict its ability to represent complex natural images.

**Flow:** Image → Convolution → Subsampling → Convolution → Subsampling → Fully Connected layers → Class scores.

## AlexNet

AlexNet expanded CNNs for large-scale natural-image classification. It uses a sequence of convolutional layers to build hierarchical features, with ReLU activations to introduce non-linearity and max-pooling to reduce spatial resolution. The early convolutional layers use relatively large receptive fields and strides; later layers use smaller filters to learn more detailed patterns. The feature extractor ends in large fully connected layers that produce class scores.

Two influential training choices are dropout in the classifier to reduce overfitting and data augmentation to increase training-image diversity. The original network also used local response normalization and was designed around the hardware constraints of its time. Its large fully connected layers account for a substantial portion of its parameters.

**Flow:** Image → Convolution + ReLU → Pooling → Convolution blocks → Pooling → Fully Connected layers + Dropout → Class scores.

## ZFNet

ZFNet follows the general AlexNet design but adjusts the early convolutional filters and strides. In particular, it uses a smaller first-layer filter and a less aggressive stride than AlexNet, preserving more spatial information in early feature maps. This gives later layers a denser representation of image structure.

ZFNet is also strongly associated with feature-visualization work: deconvolutional visualization was used to inspect what intermediate CNN layers had learned and to diagnose information lost through overly aggressive downsampling. Its overall pipeline remains AlexNet-like; the important change is how early spatial information is sampled and represented.

**Flow:** Image → Refined early convolution / ReLU → Pooling → AlexNet-style convolution stages → Fully Connected classifier.

## Architectural comparison

| Model | Feature extractor design | Downsampling and classifier | Defining distinction |
|---|---|---|---|
| LeNet-5 | A small number of convolution stages | Average subsampling; compact dense classifier | Minimal, educational CNN for simple grayscale patterns |
| AlexNet | Deeper stack of convolutions with ReLU | Max-pooling; large dense classifier with dropout | Scaled CNN for large-scale natural-image recognition |
| ZFNet | AlexNet-like stack with revised early filters/strides | Similar pooling and dense head to AlexNet | Preserves more early spatial detail and supports feature inspection |

## How to read the architectures

A convolution layer learns local filters and produces feature maps. ReLU keeps positive responses and adds non-linearity. Pooling or strided convolution reduces spatial dimensions, trading detail for a larger effective receptive field. Fully connected layers combine the extracted features into class-level decisions. When comparing these models, inspect the first-layer kernel size and stride, number of feature-extraction stages, pooling strategy, and size of the classifier—not depth alone.

**Repository note:** The model subfolders currently present are LeNet5, AlexNet, and ZFNet. This document explains the canonical architectures; implementation details should be checked against each subfolder's `model.py`.
