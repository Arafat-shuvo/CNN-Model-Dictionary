# Fully Convolutional Network (FCN)

> **Introduced:** 2015  
> **Directory:** 11_Segmentation/FCN

## 1. Motivation and core idea

FCN replaces fully connected classifier layers with convolutional layers so a network can produce spatial score maps for semantic segmentation.

## 2. Architecture and data flow

A classification backbone produces coarse feature maps; 1×1 convolution creates class score channels, transposed convolution upsamples them, and skip fusion combines coarse semantics with finer features (FCN-32s/16s/8s).

Input is usually $X∈R^(B×C×H×W)$. Convolutional feature maps encode local appearance; downsampling increases receptive field but can lose precise localization. Dense prediction therefore combines semantic context with spatial detail.

## 3. Mathematical foundations

### 3.1 Convolution

$Y[k,i,j]=b[k]+Σ_(c,u,v)W[k,c,u,v]X[c,iS+uD−P,jS+vD−P]$. Output $size=floor((N+2P−D(K−1)−1)/S+1).$

### 3.2 Model-specific mathematics

A dense layer on a flattened feature vector is equivalent to a convolution whose kernel spans the feature map. Transposed convolution learns upsampling; skip fusion adds aligned score maps: $S=Upsample(S_coarse)+S_fine.$

### 3.3 Output probabilities and objective

For pixel/class probabilities, softmax $p_c=e^(z_c)/Σ_k e^(z_k)$. Binary probability uses sigmoid $σ(z)=1/(1+e^(−z))$. Cross-entropy penalizes incorrect confidence; overlap losses such as Dice can be useful for imbalanced segmentation. For object detection, localization and classification objectives are optimized jointly.

## 4. Training workflow

1. Validate image/annotation correspondence and label definitions.
2. Split at patient/source/video level before extracting crops or frames.
3. Apply identical preprocessing at train and inference time.
4. Record augmentation, optimizer, learning rate, schedule, batch size and random seed.
5. Select checkpoints only with validation data.
6. Evaluate on a held-out test set and inspect qualitative failures.

## 5. Strengths and limitations

Simple foundational dense-prediction architecture; coarse outputs and learned upsampling can blur boundaries compared with modern decoders.

## 6. Evaluation metrics

Segmentation: Dice, IoU, sensitivity, specificity and Hausdorff distance. Detection: mAP at stated IoU thresholds, AP per class, precision/recall and inference latency. Report image size, NMS settings and confidence threshold for detectors.

## 7. PyTorch implementation guide

Use torch.nn layers for feature extraction and prediction heads. Assert output tensor shapes and coordinate conventions. For detectors, document box format (xyxy or cxcywh), normalization, matching/assignment, NMS and image resizing. Add a small-batch overfit test before full training.

## 8. Applications and model selection

Select based on object scale, boundary precision, class imbalance, latency target, hardware and annotation volume. Compare with a strong baseline and keep the data split fixed across experiments.

## 9. Reproducibility and responsible use

Avoid source/patient leakage, report external validation and inspect errors across relevant subgroups. A model's benchmark score does not guarantee deployment safety; medical use requires expert review and independent clinical validation.

## 10. Primary reference

Long et al., Fully Convolutional Networks for Semantic Segmentation (2015): https://arxiv.org/abs/1411.4038

## 11. Suggested implementation files

- model.py — architecture
- dataset.py — data and annotation pipeline
- losses.py — objective functions
- train.py — training
- evaluate.py — metrics and inference
- config.yaml — experiment settings

> **Status:** This README explains theory and mathematics; it does not claim implementation code or pretrained weights are present.