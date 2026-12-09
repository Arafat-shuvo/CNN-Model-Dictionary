# 11. Image Segmentation Architectures

> Models: U-Net · U-Net++ · Attention U-Net · ResUNet · DeepLabV3 · FCN

## Overview
Image segmentation assigns a class to each pixel. Unlike image classification, a segmentation model must preserve spatial information and return a mask aligned with the input image.

## Model comparison

| Model | Main idea | Strong point | Limitation / consideration |
|---|---|---|---|
| **FCN** | Fully convolutional pixel prediction with upsampling and skip features | Foundational end-to-end segmentation design | Predictions can be coarse without refinement |
| **U-Net** | Encoder–decoder with symmetric skip connections | Preserves fine spatial details; strong biomedical baseline | Basic skips may pass irrelevant background features |
| **U-Net++** | Nested, redesigned skip pathways | Bridges semantic gap between encoder and decoder | More connections and computation |
| **Attention U-Net** | Attention gates filter skip features | Can emphasize relevant regions | Added complexity; not guaranteed to improve results |
| **ResUNet** | Residual blocks inside U-Net-style encoder/decoder | Residual learning supports deeper feature extraction | More computation than simple U-Net |
| **DeepLabV3** | Atrous convolutions and ASPP multi-scale context | Captures objects at multiple scales | Output stride and backbone affect memory/detail |

## How to choose
- **Start with U-Net** as a clear baseline.
- Try **U-Net++** when nested multi-scale skip fusion may help.
- Try **Attention U-Net** when relevant regions are small or background is distracting.
- Try **ResUNet** when residual feature extraction is useful.
- Try **DeepLabV3** when multi-scale context is central.
- Use **FCN** as a foundational baseline or simpler fully convolutional design.

## Evaluation metrics
For binary or multiclass segmentation, report Dice, IoU, precision, recall/sensitivity and per-class scores. For boundary-sensitive tasks, consider Hausdorff distance or surface Dice. State how empty masks and class averaging are handled.

## Experimental best practices
Split by patient, subject or source before creating slices/patches. Keep image-mask transforms aligned. Fit normalization on training data only. Select checkpoints on validation data, then evaluate the test set once.

## Repository implementation
Each model has a subfolder with a model.py entry point. Inspect each file for the constructor, number of input channels and output classes. Confirm tensor shapes with a dummy forward pass.

## Important
These are educational/reference implementations. Do not assume they reproduce every detail of an original paper or production framework unless explicitly documented.
