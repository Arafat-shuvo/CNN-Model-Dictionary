# VGG-11

> **Family:** 02 VGG · **Introduced:** 2014 · **Authors:** Karen Simonyan and Andrew Zisserman

## 1. Overview
A VGG configuration with 8 convolutional and 3 fully connected layers (11 learnable layers).

## 2. Architecture
Stack 3×3 convolutions with ReLU, interleaved with five 2×2 max-pooling operations; classifier uses dense layers. Common ImageNet input is 224×224×3.

### Data flow
`Input → convolutional feature extraction → nonlinear transformation / downsampling → task head → logits or dense prediction`

Repeated small kernels increase depth while keeping design regular. Two 3×3 convolutions have an effective 5×5 receptive field with fewer parameters than one 5×5 convolution (when channel widths match).

## 3. Mathematical foundations

### Convolution
For input tensor X and kernel K, a 2-D convolution (deep-learning libraries commonly implement cross-correlation) is
```
Y[i,j,o] = b[o] + Σ_c Σ_u Σ_v K[u,v,c,o] X[iS+u−P, jS+v−P, c]
```
where S is stride, P is padding, c indexes input channels and o output channels. Output size is
```
H_out = floor((H + 2P − K_h)/S) + 1
W_out = floor((W + 2P − K_w)/S) + 1
```

### Non-linearity and objective
Parameters of a convolution: K² C_in C_out + C_out. Two 3×3 layers: 18C² versus 25C² for a single 5×5 C→C layer; receptive field grows by 2 per stride-1 3×3 layer.

For a multi-class task, softmax and cross-entropy are
```
p_k = exp(z_k) / Σ_j exp(z_j)
L_CE = −(1/N) Σ_n Σ_k y[n,k] log(p[n,k])
```
For binary or multi-label tasks, use sigmoid with binary cross-entropy as appropriate.

## 4. Why this design works
Simple and educational but memory- and compute-intensive; dense classifier contributes many parameters. Batch normalization is often added in practical variants.

## 5. Strengths and limitations
- **Strengths:** clear architectural idea; useful baseline; transferable feature representations.
- **Limitations:** performance depends on dataset size, preprocessing, regularization and compute; architecture alone does not guarantee generalization.
- **Practical note:** report parameter count, FLOPs, input resolution, latency, peak GPU memory and validation metrics.

## 6. Implementation checklist
1. Define input channels, image size and number of output classes.
2. Verify tensor shapes after every stage with a dummy batch.
3. Use train/validation/test separation without patient or subject leakage.
4. Choose augmentation and normalization using training data only.
5. Track training and validation loss; use early stopping only on validation data.
6. Save the best validation checkpoint and random seed.
7. Evaluate once on the held-out test set; report confidence intervals when feasible.

## 7. Suggested experiments
- Compare from-scratch training against transfer learning.
- Test learning rates (e.g. 1e-3, 3e-4, 1e-4) and at least three random seeds.
- Ablate normalization, augmentation and classifier/head choices.
- For segmentation, report Dice, IoU, sensitivity and specificity; for classification, report macro-F1, balanced accuracy and AUROC.

## 8. Reference
Simonyan & Zisserman, Very Deep Convolutional Networks for Large-Scale Image Recognition, ICLR 2015.

## 9. Further reading
- Original paper linked by title/author search.
- PyTorch documentation: `torch.nn.Conv2d`, `torch.nn.BatchNorm2d`, `torch.nn.ReLU`, `torch.nn.CrossEntropyLoss`.
- See the repository root README for installation, conventions and contribution guidance.

---
*This page explains the canonical concept. The implementation and exact layer configuration in this repository should be checked against its accompanying code; variants may differ from the original paper.*