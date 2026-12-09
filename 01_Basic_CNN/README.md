# 01. Basic CNN Architectures

> Models: LeNet-5 · AlexNet · ZFNet

## Overview
These networks show how early CNNs evolved from small digit classifiers into large-scale image-recognition models. They are useful for learning convolution, pooling, receptive fields and hierarchical feature extraction.

## Model comparison

| Model | Main idea | Typical design | Strength | Limitation |
|---|---|---|---|---|
| **LeNet-5** (1998) | Early CNN for handwritten digits | Small convolution/subsampling stages and dense classifier | Tiny and easy to understand | Limited capacity for complex images |
| **AlexNet** (2012) | Deep CNN for large-scale classification | Five convolutional layers, ReLU, max pooling and dense classifier | Demonstrated the impact of deep CNNs and GPU training | Large classifier and high compute demand |
| **ZFNet** (2013) | Refined AlexNet using visualization insights | AlexNet-like design with adjusted early filters/strides | Preserves more early spatial detail | Still a relatively heavy early CNN |

## Understand the differences
- **LeNet-5 → AlexNet:** task and scale changed—from small grayscale digits to large RGB images. AlexNet is deeper and uses ReLU and dropout.
- **AlexNet → ZFNet:** ZFNet refined early convolution settings to preserve more spatial information.
- Choose **LeNet-5** to learn CNN basics or build a tiny baseline.
- Choose **AlexNet** to study the 2012 deep-learning breakthrough.
- Choose **ZFNet** to study feature visualization and convolution design.

## Typical data flow
Image → convolution + activation → pooling → repeated feature extraction → flatten → classifier → class scores.

## What to compare
Use the same dataset split and preprocessing. Record accuracy, macro-F1, parameter count, training time, inference latency and peak GPU memory. Do not compare raw accuracy across different datasets.

## Repository implementation
Each model has its own folder and model.py entry point. Inspect that file for the constructor and expected input shape before training.

## References
LeCun et al. (1998), *Gradient-Based Learning Applied to Document Recognition*; Krizhevsky et al. (2012), *ImageNet Classification with Deep Convolutional Neural Networks*; Zeiler & Fergus (2013), *Visualizing and Understanding Convolutional Networks*.
