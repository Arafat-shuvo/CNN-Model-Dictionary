# Inception / GoogLeNet

> **Model family:** 04 Inception

## 1. Overview and intuition
Parallel branches apply 1×1, 3×3, 5×5 convolutions and pooling, then concatenate channels. 1×1 convolutions reduce channels before costly filters.

## 2. Architecture
Parallel branches apply 1×1, 3×3, 5×5 convolutions and pooling, then concatenate channels. 1×1 convolutions reduce channels before costly filters.

A CNN input is usually a tensor X ∈ R^(N×C×H×W). Convolutions learn local filters, nonlinearities increase representational power, and downsampling changes spatial resolution. The final head depends on the task: global pooling plus a dense layer for classification, or per-pixel logits for segmentation.

## 3. Mathematical foundations

### 2-D convolution
~~~text
Y[i,j,o] = b[o] + Σ_c Σ_u Σ_v K[u,v,c,o] X[iS+u−P,jS+v−P,c]
H_out = floor((H+2P−K_h)/S)+1
W_out = floor((W+2P−K_w)/S)+1
~~~
Here S is stride, P padding, K kernel size, c input channel and o output channel. Deep-learning libraries generally implement cross-correlation (the kernel is not flipped).

### Architecture-specific equation
~~~text
Y=Concat(f1(X),f3(X),f5(X),fpool(X), channel). 1×1 projection cost is H·W·C_in·C_mid.
~~~

### Classification objective
~~~text
p_k = exp(z_k)/Σ_j exp(z_j)
L_CE = −(1/N)Σ_nΣ_k y[n,k] log(p[n,k])
~~~
For segmentation, compute the objective over pixels. Dice, IoU, focal or class-weighted cross-entropy can help with imbalance; state the exact formula and reduction used.

## 4. Why the architecture works
Captures multi-scale patterns efficiently; branching and concatenation complicate implementation.

## 5. Strengths and limitations
- **Strength:** established design principle and useful research baseline.
- **Limitation:** accuracy depends on data quality, preprocessing, optimization, regularization and compute.
- **Trade-offs:** compare parameter count, FLOPs, inference latency, peak memory and predictive quality.

## 6. Implementation checklist
1. Define input channels, spatial size and output classes.
2. Verify every intermediate tensor shape with a dummy batch.
3. Match normalization to pretrained weights when using transfer learning.
4. Split data before augmentation; prevent patient/subject leakage.
5. Save configuration, random seed, optimizer, scheduler and best validation checkpoint.
6. Use nearest-neighbor interpolation for discrete segmentation masks.

## 7. Evaluation protocol
For classification report accuracy, balanced accuracy, macro-F1, AUROC and confusion matrix. For segmentation report Dice, IoU, sensitivity, specificity and per-class metrics. Use multiple seeds and report mean ± standard deviation; keep the test set untouched until final evaluation.

## 8. Reference
Szegedy et al., Going Deeper with Convolutions, CVPR 2015.

## 9. Further study
Read the original paper and compare the canonical architecture with the implementation in this folder. Useful PyTorch modules include Conv2d, BatchNorm2d, LayerNorm, MaxPool2d, AdaptiveAvgPool2d and CrossEntropyLoss.

---
*This is a theory and mathematics guide. Check the accompanying source code for the exact implementation variant and configuration.*
