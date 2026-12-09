# LeNet-5

> **Introduced:** 1998  
> **Folder:** 01_Basic_CNN/LeNet5

## 1. Overview and motivation

LeNet-5 is one of the earliest successful convolutional neural networks and an important starting point for understanding modern deep learning in vision. It was designed primarily for handwritten character and digit recognition, where the input is small, often grayscale, and the target classes have relatively simple visual structure. Its architecture alternates trainable convolutional feature extraction with spatial subsampling, then uses fully connected layers to map the learned representation to class scores.

The central motivation was to exploit the spatial structure of images rather than flattening every pixel immediately into a conventional dense classifier. Local receptive fields allow a filter to detect a pattern wherever it appears, while shared weights reduce the number of parameters. Subsampling progressively reduces spatial resolution and makes later layers less sensitive to small translations. The resulting hierarchy moves from local edges and strokes toward combinations that represent digit parts and complete characters.

**Comparison with related models.** Compared with AlexNet, LeNet-5 is dramatically smaller, shallower and computationally cheaper. It is suited to low-resolution grayscale inputs, whereas AlexNet was designed for large-scale RGB natural-image classification and uses ReLU, dropout and GPU-oriented training. Compared with VGG, LeNet-5 does not use long stacks of uniform 3×3 convolutions; VGG deliberately increases depth and representational capacity at much higher computational cost. Compared with modern lightweight CNNs such as MobileNet, LeNet-5 is historically important and simple to inspect, but it does not use depthwise-separable convolutions or modern efficiency-oriented design.

LeNet-5 is an excellent educational baseline for convolution, weight sharing, feature maps and pooling. For contemporary datasets with complex backgrounds, many object categories or high-resolution images, its limited depth and capacity are major constraints. Its performance should therefore be interpreted in relation to the scale and difficulty of the task, not compared directly with modern networks without controlling the data and training setup.

## 2. Architecture and data flow

Input 32×32 grayscale → C1(6, 5×5) → S2(2×2 subsampling) → C3(16, 5×5 partial connections) → S4 → C5(120) → F6(84) → 10 outputs.

A CNN input is commonly $X ∈ R^(B×C×H×W)$: batch, channels, height and width. Early layers learn edges/textures; deeper layers combine them into semantic patterns. Exact tensor sizes depend on padding, stride, dilation and pooling.

## 3. Mathematical foundations

### 3.1 Convolution

$Y[k,i,j] = b[k] + Σ(c,u,v) W[k,c,u,v] X[c, iS+uD−P, jS+vD−P].$

Here W is a learnable kernel, b is bias, S stride, D dilation and P padding. Output size per axis is floor((N+2P−D(K−1)−1)/S+1).

### 3.2 Model-specific principle

Valid convolution: $H_out=floor((H+2P−K)/S)+1$. Feature map $y(i,j,k)=φ(Σ_c,u,v W(k,c,u,v)x(c,i+u,j+v)+b_k)$. Classic LeNet used trainable subsampling; modern versions often use max/average pooling.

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

Small educational baseline; low compute and clear local-feature hierarchy. Limited capacity and 32×32-era design; not a strong modern high-resolution baseline.

## 7. Evaluation

For classification report accuracy, macro-F1, per-class precision/recall, confusion matrix and ROC-AUC where appropriate. For segmentation report Dice, IoU, sensitivity and Hausdorff distance; for detection report mAP at stated IoU thresholds. Include parameter count, FLOPs, latency, input size and hardware for fair comparisons.

## 8. PyTorch implementation guide

Build the network from torch.nn convolution, activation, normalization, pooling, feature blocks and a task-specific head. Keep model definition separate from the training loop. Test tensor shapes with a dummy batch and verify gradients before long training. Record framework and CUDA versions.

## 9. Practical use

Choose this model when its accuracy/complexity trade-off matches the dataset size, image resolution, compute budget and target task. Compare it with a simpler baseline and a current strong baseline; historical importance does not guarantee best performance today.

## 10. Limitations and responsible use

Benchmark performance alone does not establish generalization. Check class imbalance, domain shift, calibration, subgroup performance and data leakage. Medical predictions are research support only and require external validation and qualified clinical oversight.

## 11. Original reference

LeCun et al., Gradient-Based Learning Applied to Document Recognition (1998): https://ieeexplore.ieee.org/document/726791

## 12. Suggested files

- model.py — architecture definition
- train.py — reproducible training entry point
- evaluate.py — inference and metrics
- config.yaml — experiment settings

> **Implementation status:** This document explains the model. It does not claim that code, pretrained weights or benchmark results are already included.