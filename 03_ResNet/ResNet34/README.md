# ResNet-34

> **Introduced:** 2015  
> **Folder:** 03_ResNet/ResNet34

## 1. Overview and motivation

ResNet34 is a 34-layer convolutional network built from the same residual-learning principle as ResNet18, but with more basic residual blocks distributed across its stages. Each basic block typically contains two 3×3 convolutions and an identity shortcut. If the input and output shapes differ, a projection shortcut can align the dimensions before addition.

The model was designed to increase feature-extraction depth while retaining the training advantages of residual connections. The shortcut allows a block to preserve the incoming representation and learn a residual update, which can improve gradient flow and make deeper models easier to optimize than comparable plain CNNs. ResNet34 is therefore a useful middle ground between a compact residual backbone and much deeper bottleneck-based networks.

**Comparison with related models.** Compared with ResNet18, ResNet34 contains more basic blocks and can learn more complex representations, but consumes more compute and memory. Compared with ResNet50, it uses basic two-convolution blocks rather than bottleneck blocks; ResNet50 is deeper and often more parameter-efficient per layer through channel reduction and expansion. Compared with VGG19, ResNet34 adds identity shortcuts, which directly address optimization challenges in deeper networks. Compared with DenseNet, ResNet adds features by element-wise addition, whereas DenseNet concatenates earlier feature maps and preserves them explicitly.

ResNet34 is suitable for transfer learning and as an encoder in segmentation pipelines when more capacity than ResNet18 is needed. It is not automatically superior: dataset size, overfitting risk, input resolution and hardware should determine the choice. Report the exact pretrained checkpoint and whether the backbone was frozen or fine-tuned.

## 2. Architecture and data flow

Four residual stages use [3,4,6,3] basic blocks; stage widths 64,128,256,512; downsampling occurs at stage transitions; global average pooling before classification.

A CNN input is commonly $X ∈ R^(B×C×H×W)$: batch, channels, height and width. Early layers learn edges/textures; deeper layers combine them into semantic patterns. Exact tensor sizes depend on padding, stride, dilation and pooling.

## 3. Mathematical foundations

### 3.1 Convolution

$Y[k,i,j] = b[k] + Σ(c,u,v) W[k,c,u,v] X[c, iS+uD−P, jS+vD−P].$

Here W is a learnable kernel, b is bias, S stride, D dilation and P padding. Output size per axis is floor((N+2P−D(K−1)−1)/S+1).

### 3.2 Model-specific principle

Each block computes $y=ReLU(F(x)+x)$. For dimension-changing blocks, shortcut uses a 1×1 projection with stride 2. Additive identity path lets the block learn a residual correction.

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

More capacity than ResNet18 while simpler than bottleneck ResNets; higher compute and memory demand.

## 7. Evaluation

For classification report accuracy, macro-F1, per-class precision/recall, confusion matrix and ROC-AUC where appropriate. For segmentation report Dice, IoU, sensitivity and Hausdorff distance; for detection report mAP at stated IoU thresholds. Include parameter count, FLOPs, latency, input size and hardware for fair comparisons.

## 8. PyTorch implementation guide

Build the network from torch.nn convolution, activation, normalization, pooling, feature blocks and a task-specific head. Keep model definition separate from the training loop. Test tensor shapes with a dummy batch and verify gradients before long training. Record framework and CUDA versions.

## 9. Practical use

Choose this model when its accuracy/complexity trade-off matches the dataset size, image resolution, compute budget and target task. Compare it with a simpler baseline and a current strong baseline; historical importance does not guarantee best performance today.

## 10. Limitations and responsible use

Benchmark performance alone does not establish generalization. Check class imbalance, domain shift, calibration, subgroup performance and data leakage. Medical predictions are research support only and require external validation and qualified clinical oversight.

## 11. Original reference

He et al. (2015): https://arxiv.org/abs/1512.03385

## 12. Suggested files

- model.py — architecture definition
- train.py — reproducible training entry point
- evaluate.py — inference and metrics
- config.yaml — experiment settings

> **Implementation status:** This document explains the model. It does not claim that code, pretrained weights or benchmark results are already included.