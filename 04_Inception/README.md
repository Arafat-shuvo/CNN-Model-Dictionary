# Inception / GoogLeNet

> **Family:** 04 Inception · **Introduced:** 2014 · **Authors:** Christian Szegedy et al.

## 1. Overview
A multi-branch CNN that processes features at several spatial scales in parallel.

## 2. Architecture and data flow
An Inception module applies parallel 1×1, 3×3 and 5×5 convolutions plus pooling, then concatenates channels. 1×1 convolutions reduce channel dimensions before expensive operations. GoogLeNet stacks modules and uses global average pooling; original network also used auxiliary classifiers.

Parallel branches capture fine and coarse patterns. 1×1 bottlenecks reduce computation; concatenation preserves complementary feature types.

## 3. Mathematical explanation

### Convolution and feature maps
A convolutional layer computes
```
Y[i,j,o] = b[o] + Σ_c Σ_u Σ_v K[u,v,c,o] X[iS+u−P,jS+v−P,c]
```
where K is the kernel, S stride, P padding, c input channel and o output channel. The output spatial size is
```
H_out = floor((H + 2P − K_h)/S) + 1
W_out = floor((W + 2P − K_w)/S) + 1
```

### Architecture-specific equation
```
Y=Concat(f_1(X), f_3(X), f_5(X), f_pool(X), dim=channels). A 1×1 projection maps C_in→C_mid at cost H·W·C_in·C_mid instead of applying a large kernel directly to all channels.
```

### Prediction and loss
For classification, logits z are converted to probabilities by p_k=exp(z_k)/Σ_j exp(z_j), and cross-entropy is L=−Σ_k y_k log p_k. For segmentation, use pixel-wise cross-entropy, Dice loss, IoU loss or a justified combination. Define the exact reduction and class weighting in experiments.

## 4. Design intuition
Efficient multi-scale representation; more complex branch shapes and concatenation make implementation less straightforward. Later Inception versions factorized convolutions.

## 5. Strengths, limitations and use cases
- **Strengths:** useful architectural principle and established baseline.
- **Limitations:** trade-offs in compute, memory, optimization and dataset size; compare against a suitable baseline.
- **Use cases:** image classification, feature extraction, detection or segmentation as appropriate to the architecture.

## 6. Practical implementation notes
1. Check input tensor layout (N,C,H,W) and expected normalization.
2. Confirm all intermediate shapes and channel dimensions.
3. Match pretrained-weight preprocessing when transfer learning.
4. For segmentation, resize logits/labels consistently and use nearest-neighbor interpolation for class masks.
5. Prevent subject/patient leakage when splitting medical datasets.
6. Record optimizer, learning-rate schedule, batch size, seed, hardware and software versions.

## 7. Evaluation and experiments
Report task-appropriate metrics. Classification: accuracy, balanced accuracy, macro-F1, AUROC and confusion matrix. Segmentation: Dice, IoU, sensitivity, specificity and per-class scores. Also report parameter count, FLOPs, latency and peak memory. Run multiple seeds and include mean ± standard deviation.

## 8. Reference
Szegedy et al., Going Deeper with Convolutions, CVPR 2015.

## 9. Further reading
- Original paper named above.
- PyTorch modules: `Conv2d`, `BatchNorm2d`, `LayerNorm`, `MaxPool2d`, `AdaptiveAvgPool2d`, `CrossEntropyLoss`.
- Root repository README for project setup and coding conventions.

---
*This document explains the canonical model family. Check the accompanying implementation for the exact variant and layer settings; this repository may include educational adaptations.*