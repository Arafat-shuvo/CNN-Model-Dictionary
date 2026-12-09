# ResNet-18

> **Introduced:** 2015  
> **Folder:** 03_ResNet/ResNet18

## 1. Overview and motivation

ResNet18 is a compact member of the Residual Network family. It organizes convolutional layers into residual blocks, where a block learns a transformation of its input and adds the original input back through an identity shortcut whenever tensor dimensions permit. This simple connection changes the optimization problem: instead of forcing a stack of layers to learn a complete mapping, the block can learn a residual correction to the input representation.

The motivation came from the difficulty of optimizing very deep plain networks. Adding layers does not automatically improve training accuracy; deeper plain networks can become harder to optimize. Identity shortcuts provide a direct path for information and gradients, helping the network train effectively while learning progressively refined features. ResNet18 uses the basic two-convolution residual block and is relatively lightweight compared with deeper ResNet variants.

**Comparison with related models.** Compared with ResNet34, ResNet18 has fewer residual blocks and lower computational cost, making it a practical baseline for smaller datasets or limited hardware. ResNet34 uses the same basic-block idea but adds depth. Compared with VGG16, ResNet18 introduces shortcut connections and generally offers a more optimization-friendly design. Compared with ResNet50, ResNet18 uses basic blocks rather than bottleneck blocks; ResNet50 is deeper and uses 1×1–3×3–1×1 transformations to manage channel dimensions and computation.

ResNet18 is often a good first residual baseline for transfer learning, medical image classification and moderate-scale vision tasks. For small datasets, pretrained weights and careful augmentation may matter more than choosing a deeper variant. For dense prediction, its encoder can be paired with a decoder, but the classification head must be adapted or removed.

## 2. Architecture and data flow

Stem 7×7 convolution + max pool; four stages with [2,2,2,2] basic residual blocks and channels 64,128,256,512; global average pooling and classifier.

A CNN input is commonly $X ∈ R^(B×C×H×W)$: batch, channels, height and width. Early layers learn edges/textures; deeper layers combine them into semantic patterns. Exact tensor sizes depend on padding, stride, dilation and pooling.

## 3. Mathematical foundations

### 3.1 Convolution

$Y[k,i,j] = b[k] + Σ(c,u,v) W[k,c,u,v] X[c, iS+uD−P, jS+vD−P].$

Here W is a learnable kernel, b is bias, S stride, D dilation and P padding. Output size per axis is floor((N+2P−D(K−1)−1)/S+1).

### 3.2 Model-specific principle

Basic block: $y=F(x,W)+x$. If dimensions differ, use projection $y=F(x)+W_s x$. Gradient ∂L/∂$x=∂L/∂y·(I+∂F/∂x), providing an identity gradient path.$

### 3.3 Activation and normalization

$ReLU(x)=max(0,x)$. Batch normalization: $x̂=(x−μ_B)/sqrt(σ²_B+ε), then y=γx̂+β$. These operations introduce non-linearity and can stabilize optimization.

## 4. Training objective

For single-label classification, cross-entropy is $L=−(1/N)Σ_nΣ_c y[n,c]log p[n,c]$, where $p=softmax(z)$. For multi-label tasks use an appropriate binary cross-entropy objective. Match the loss to the task and label encoding.

## 5. Training workflow

1. Split data at the correct independent unit (patient/person/video/site when applicable).
2. Apply consistent resizing/cropping; calculate normalization statistics on training data only.
3. Initialize from scratch or document the pretrained checkpoint.
4. Record optimizer, learning rate, batch size, scheduler, epochs and random seed.
5. Monitor validation metrics and avoid tuning against the test set.
6. Evaluate on a held-out test set; report repeated-seed variation where feasible.

## 6. Strengths and limitations

Good speed/accuracy balance and excellent baseline; less expressive than deeper variants on some large-scale tasks.

## 7. Evaluation

For classification report accuracy, macro-F1, per-class precision/recall, confusion matrix and ROC-AUC where appropriate. For segmentation report Dice, IoU, sensitivity and Hausdorff distance; for detection report mAP at stated IoU thresholds. Include parameter count, FLOPs, latency, input size and hardware for fair comparisons.

## 8. PyTorch implementation guide

Build the network from torch.nn convolution, activation, normalization, pooling, feature blocks and a task-specific head. Keep model definition separate from the training loop. Test tensor shapes with a dummy batch and verify gradients before long training. Record framework and CUDA versions.

## 9. Practical use

Choose this model when its accuracy/complexity trade-off matches the dataset size, image resolution, compute budget and target task. Compare it with a simpler baseline and a current strong baseline; historical importance does not guarantee best performance today.

## 10. Limitations and responsible use

Benchmark performance alone does not establish generalization. Check class imbalance, domain shift, calibration, subgroup performance and data leakage. Medical predictions are research support only and require external validation and qualified clinical oversight.

## 11. Original reference

He et al., Deep Residual Learning for Image Recognition (2015): https://arxiv.org/abs/1512.03385

## 12. Suggested files

- model.py — architecture definition
- train.py — reproducible training entry point
- evaluate.py — inference and metrics
- config.yaml — experiment settings

> **Implementation status:** This document explains the model. It does not claim that code, pretrained weights or benchmark results are already included.