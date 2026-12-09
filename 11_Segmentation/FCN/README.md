# Fully Convolutional Network (FCN)

> **Category:** 11 Segmentation  
> **Task:** Dense medical/semantic prediction

## 1. Concept and motivation
Replaces dense classifier layers with convolutional prediction layers and upsamples coarse score maps to produce dense pixel predictions; skip variants fuse shallow and deep features.

## 2. Architecture
Replaces dense classifier layers with convolutional prediction layers and upsamples coarse score maps to produce dense pixel predictions; skip variants fuse shallow and deep features.

A typical image tensor is X∈R^(N×C×H×W); volumetric models use X∈R^(N×C×D×H×W). Feature extractors transform the input into increasingly semantic representations. Task heads produce class scores, boxes or per-pixel/per-voxel logits.

## 3. Mathematical foundations

### Convolution
~~~text
Y[i,j,o] = b[o] + Σ_cΣ_uΣ_v K[u,v,c,o]X[iS+u−P,jS+v−P,c]
H_out = floor((H+2P−K_h)/S)+1
W_out = floor((W+2P−K_w)/S)+1
~~~
For 3D convolution, add depth index and kernel dimension. S is stride, P padding and K kernel size.

### Model-specific mathematics
~~~text
Score map S=fθ(X); upsample S to input size. For stride s, transposed convolution can learn upsampling; bilinear interpolation uses fixed weights. Pixel loss L=−Σ_iΣ_c y_ic log softmax(S_i)_c.
~~~

### Loss and optimization
For classification, cross-entropy is L_CE=−Σ_k y_k log p_k, where p=softmax(z). Dense prediction often combines cross-entropy with overlap loss (Dice/IoU). Detection uses task-specific classification, objectness and localization losses. Select losses to match annotation type and class imbalance; state all coefficients.

## 4. Why it works
Simple foundation for semantic segmentation; coarse output stride can blur boundaries without skip fusion or refinement.

## 5. Strengths and limitations
- **Strength:** addresses a specific context, localization, efficiency or multi-scale challenge.
- **Limitation:** results depend on exact model version, data protocol, annotation quality and preprocessing.
- **Reproducibility:** record image spacing/resolution, input size, class mapping, augmentation, loss weights and postprocessing.

## 6. Implementation and data checklist
1. Define the task, label format, coordinate convention and class order.
2. Check tensor shapes and output-to-input coordinate mapping.
3. Split at patient/subject level for medical datasets before extracting slices or patches.
4. Apply normalization using training-set statistics and document intensity windowing/resampling.
5. For detection, document anchor/assignment/NMS settings and IoU thresholds.
6. For segmentation, use nearest-neighbor interpolation for label maps and evaluate in physical space when appropriate.
7. Save configuration, random seeds, checkpoints and software/hardware versions.

## 7. Evaluation
- **Segmentation:** Dice, IoU, sensitivity, specificity, per-class scores, surface Dice/HD95 when boundary quality matters.
- **Detection:** mAP at stated IoU thresholds, precision, recall and per-class AP.
- **Classification:** accuracy, balanced accuracy, macro-F1, AUROC and confusion matrix.
Report mean ± standard deviation across seeds or folds where feasible. Never tune on the final test set.

## 8. Reference
Long et al., Fully Convolutional Networks for Semantic Segmentation, CVPR 2015.

## 9. Research notes
This page describes the core idea, not every version in the model family. Read the cited paper and inspect the local implementation/configuration before claiming exact reproduction. Compare against a simple baseline and perform ablations of the central architectural component.

---
*Theory guide for study and reproducible experimentation. The accompanying implementation may be an educational variant rather than a byte-for-byte reproduction of the original paper.*
