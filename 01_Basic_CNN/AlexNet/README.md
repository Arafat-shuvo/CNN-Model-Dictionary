# AlexNet

> **Introduced:** 2012  
> **Folder:** 01_Basic_CNN/AlexNet

## 1. Overview and motivation

AlexNet is a landmark convolutional neural network introduced for large-scale image classification and made deep CNNs practical for computer vision. Its major contribution was not simply increasing depth: it demonstrated that a carefully engineered convolutional pipeline, trained on a large dataset with GPU acceleration, could learn useful visual representations directly from pixels. The model combines convolution, nonlinear activation, spatial downsampling and a dense classification head. Its original design also used ReLU activations, dropout, data augmentation and overlapping max-pooling to improve optimization and reduce overfitting.

The motivation behind AlexNet was to overcome the limitations of hand-crafted visual features and shallow classifiers. Instead of manually designing edge, texture or shape descriptors, the network learns a hierarchy: early filters respond to simple patterns, intermediate layers combine them into motifs and object parts, and deeper layers represent more semantic structures. This hierarchical feature learning became a foundation for later CNN architectures.

**Comparison with related models.** Compared with LeNet-5, AlexNet is substantially deeper and wider, was designed for much larger and more varied images, and uses ReLU and dropout to support large-scale training. LeNet-5 is a compact historical network suited to small grayscale digit images; AlexNet targets complex natural-image recognition. Compared with ZFNet, AlexNet is the baseline architecture that ZFNet refined: ZFNet adjusted early filter sizes and strides after visualizing learned features, improving the preservation of spatial information. Compared with VGG, AlexNet is shallower and uses larger early filters and a less uniform design, while VGG relies on repeated small 3×3 convolutions for a more systematic depth increase.

AlexNet remains valuable for learning CNN history, understanding the effect of ReLU/dropout and establishing a reproducible baseline. It is usually not the first choice for a modern deployment because its dense layers contain many parameters and newer architectures generally provide better accuracy, efficiency or scalability.

## 2. Architecture and data flow

Five convolutional layers followed by three fully connected layers; overlapping max-pooling, ReLU after most layers, dropout in dense layers. Original input 227×227 RGB; final classifier has 1000 classes.

A CNN input is commonly $X ∈ R^(B×C×H×W)$: batch, channels, height and width. Early layers learn edges/textures; deeper layers combine them into semantic patterns. Exact tensor sizes depend on padding, stride, dilation and pooling.

## 3. Mathematical foundations

### 3.1 Convolution

$Y[k,i,j] = b[k] + Σ(c,u,v) W[k,c,u,v] X[c, iS+uD−P, jS+vD−P].$

Here W is a learnable kernel, b is bias, S stride, D dilation and P padding. Output size per axis is floor((N+2P−D(K−1)−1)/S+1).

### 3.2 Model-specific principle

ReLU: $f(x)=max(0,x)$. Cross-entropy: $L=−Σ_c y_c log softmax(z)_c$. Dropout: $h̃=m⊙h/(1−p), m_i~Bernoulli(1−p)$. Convolution shares kernels across spatial positions.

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

Historically important and easy to study; high parameter count, memory use and outdated dense classifier compared with modern networks.

## 7. Evaluation

For classification report accuracy, macro-F1, per-class precision/recall, confusion matrix and ROC-AUC where appropriate. For segmentation report Dice, IoU, sensitivity and Hausdorff distance; for detection report mAP at stated IoU thresholds. Include parameter count, FLOPs, latency, input size and hardware for fair comparisons.

## 8. PyTorch implementation guide

Build the network from torch.nn convolution, activation, normalization, pooling, feature blocks and a task-specific head. Keep model definition separate from the training loop. Test tensor shapes with a dummy batch and verify gradients before long training. Record framework and CUDA versions.

## 9. Practical use

Choose this model when its accuracy/complexity trade-off matches the dataset size, image resolution, compute budget and target task. Compare it with a simpler baseline and a current strong baseline; historical importance does not guarantee best performance today.

## 10. Limitations and responsible use

Benchmark performance alone does not establish generalization. Check class imbalance, domain shift, calibration, subgroup performance and data leakage. Medical predictions are research support only and require external validation and qualified clinical oversight.

## 11. Original reference

Krizhevsky, Sutskever & Hinton, ImageNet Classification with Deep Convolutional Neural Networks (2012): https://papers.nips.cc/paper/2012/hash/c399862d3b9d6b76c8436e924a68c45b-Abstract.html

## 12. Suggested files

- model.py — architecture definition
- train.py — reproducible training entry point
- evaluate.py — inference and metrics
- config.yaml — experiment settings

> **Implementation status:** This document explains the model. It does not claim that code, pretrained weights or benchmark results are already included.