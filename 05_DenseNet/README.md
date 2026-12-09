# DenseNet

> **Introduced:** 2016  
> **Directory:** 05_DenseNet

## 1. Motivation and core idea

DenseNet connects each layer to every later layer within a dense block, encouraging feature reuse and direct gradient flow.

## 2. Architecture

A dense block has L layers; each layer receives concatenated outputs of all preceding layers. Transition layers use batch normalization, 1×1 convolution and average pooling to compress/downsample. Common variants: DenseNet-121/169/201.

The input image tensor is $X∈R^(B×C×H×W)$. Convolutional stages learn local patterns; downsampling increases receptive field while reducing spatial resolution. For dense prediction, preserving high-resolution information is especially important.

## 3. Mathematical foundations

### 3.1 Convolution operator

$Y[k,i,j]=b[k]+Σ_(c,u,v)W[k,c,u,v]X[c,iS+uD−P,jS+vD−P]$. Output size: floor((N+2P−D(K−1)−1)/S+1).

### 3.2 Model-specific mathematics

$x_l=H_l([x_0,x_1,...,x_(l−1)])$, where [.] denotes channel concatenation. If each layer adds growth rate k channels, $C_l=C_0+k·l$. A compression factor θ gives $C_out=floor(θC_in) at transitions.$

### 3.3 Feature aggregation and nonlinearities

$ReLU(x)=max(0,x)$; $GELU(x)=xΦ(x)$. Concatenation joins channels and addition combines aligned tensors elementwise. These operations are not interchangeable: concatenation increases channel count, while addition requires compatible shapes.

## 4. Loss functions

For classification use cross-entropy. For binary/multiclass segmentation, common choices include Dice loss $L_Dice=1−(2Σ_i p_i y_i+ε)/(Σ_i p_i+Σ_i y_i+ε), cross-entropy$, or a weighted combination $L=λL_CE+(1−λ)L_Dice$. For detection use classification, box-regression and objectness terms appropriate to the detector. Match the objective to the task.

## 5. Training recipe

1. Verify labels, image-mask alignment and class mapping.
2. Split by patient/site/source before creating slices or patches.
3. Fit normalization on training data only; apply identical preprocessing at validation and test time.
4. Record optimizer, LR schedule, batch size, epochs, augmentation and seed.
5. Select checkpoints using validation metrics; never tune on the test set.
6. Report multiple metrics and computational cost.

## 6. Strengths and limitations

Feature reuse and parameter efficiency; concatenated activations consume memory and can make implementation slower without memory-efficient kernels.

## 7. Evaluation metrics

For segmentation: Dice, IoU, sensitivity, specificity, precision, Hausdorff distance and per-class results. For classification: accuracy, macro-F1, ROC-AUC and calibration. For detection: mAP with explicit IoU thresholds. State whether metrics are averaged per image, per patient or globally.

## 8. PyTorch implementation checklist

Use torch.nn modules for convolution, normalization, activation, pooling and upsampling. Check all tensor dimensions at concatenation/addition points. Add a dummy forward pass, gradient test and deterministic evaluation test. Separate model, dataset, loss, training and evaluation code.

## 9. Applications and model selection

Choose the architecture based on spatial detail, target classes, data volume, annotation quality, GPU memory and inference constraints. Compare against a simple baseline and document all preprocessing and postprocessing.

## 10. Reproducibility and responsible use

Avoid patient-level leakage, report external validation when available, inspect failure cases and assess domain shift. Medical segmentation outputs are not clinical diagnoses and require expert review and prospective validation.

## 11. Primary reference

Huang et al., Densely Connected Convolutional Networks (2016): https://arxiv.org/abs/1608.06993

## 12. Suggested implementation files

- model.py — network definition
- train.py — training loop
- losses.py — task-specific objectives
- metrics.py — evaluation metrics
- evaluate.py — validation/test inference
- config.yaml — reproducible configuration

> **Status:** This README provides theory and equations; it does not claim that implementation code or pretrained weights are present.