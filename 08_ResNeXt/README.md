# ResNeXt

> **Introduced:** 2016  
> **Directory:** 08_ResNeXt

## 1. Motivation and core idea

ResNeXt extends residual learning with aggregated transformations: multiple parallel paths of the same topology are combined, emphasizing cardinality.

## 2. Architecture

A ResNeXt block uses grouped convolutions inside a bottleneck. A common notation is 32×4d: cardinality 32 and bottleneck width 4 per group in the paper's convention.

The input tensor is $X∈R^(B×C×H×W)$. Convolutional stages learn local patterns; downsampling increases receptive field while reducing spatial resolution. For dense prediction, preserving high-resolution information is especially important.

## 3. Mathematical foundations

### 3.1 Convolution operator

$Y[k,i,j]=b[k]+Σ_(c,u,v)W[k,c,u,v]X[c,iS+uD−P,jS+vD−P]$. Output size: floor((N+2P−D(K−1)−1)/S+1).

### 3.2 Model-specific mathematics

Aggregated transform $F(x)=Σ_(i=1)^C T_i(x)$, where C is cardinality. Group convolution partitions channels into G groups; each group performs its own convolution, reducing cross-group connections and computation.

### 3.3 Feature aggregation and nonlinearities

$ReLU(x)=max(0,x)$; $GELU(x)=xΦ(x)$. Concatenation joins channels and addition combines aligned tensors elementwise. Concatenation increases channel count, while addition requires compatible shapes.

## 4. Loss functions

For classification use cross-entropy. For segmentation, Dice loss is $L_Dice=1−(2Σ_i p_i y_i+ε)/(Σ_i p_i+Σ_i y_i+ε)$; cross-entropy or a weighted combination $L=λL_CE+(1−λ)L_Dice is also common$. Match the objective to the task.

## 5. Training recipe

1. Verify labels, image-mask alignment and class mapping.
2. Split by patient/site/source before creating slices or patches.
3. Fit normalization on training data only; apply identical preprocessing at validation/test time.
4. Record optimizer, LR schedule, batch size, epochs, augmentation and seed.
5. Select checkpoints using validation metrics; never tune on the test set.
6. Report multiple metrics and computational cost.

## 6. Strengths and limitations

Cardinality provides a clean capacity axis and strong accuracy; grouped-convolution efficiency depends on hardware and channel divisibility.

## 7. Evaluation metrics

For segmentation: Dice, IoU, sensitivity, specificity, precision, Hausdorff distance and per-class results. For classification: accuracy, macro-F1, ROC-AUC and calibration. State whether metrics are averaged per image, per patient or globally.

## 8. PyTorch implementation checklist

Use torch.nn modules for convolution, normalization, activation, pooling and upsampling. Check tensor dimensions at concatenation/addition points. Add a dummy forward pass, gradient test and deterministic evaluation test. Separate model, dataset, loss, training and evaluation code.

## 9. Applications and model selection

Choose the architecture based on spatial detail, target classes, data volume, annotation quality, GPU memory and inference constraints. Compare against a simple baseline and document preprocessing/postprocessing.

## 10. Reproducibility and responsible use

Avoid patient-level leakage, report external validation when available, inspect failure cases and assess domain shift. Medical segmentation outputs are not clinical diagnoses and require expert review and prospective validation.

## 11. Primary reference

Xie et al., Aggregated Residual Transformations for Deep Neural Networks (2016): https://arxiv.org/abs/1611.05431

## 12. Suggested implementation files

- model.py — network definition
- train.py — training loop
- losses.py — task-specific objectives
- metrics.py — evaluation metrics
- evaluate.py — validation/test inference
- config.yaml — reproducible configuration

> **Status:** This README provides theory and equations; it does not claim that implementation code or pretrained weights are present.