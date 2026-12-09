# DeepLabV3

> **Category:** 11 Segmentation  
> **Task:** Dense medical/semantic prediction

## 1. Concept and motivation
Semantic segmentation architecture using atrous (dilated) convolution and Atrous Spatial Pyramid Pooling (ASPP) to capture multiple context scales.

## 2. Architecture
Semantic segmentation architecture using atrous (dilated) convolution and Atrous Spatial Pyramid Pooling (ASPP) to capture multiple context scales.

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
For dilation rate r: Y[i,j]=Σ_uΣ_v K[u,v]X[i+r·u,j+r·v]. Effective kernel size K_eff=K+(K−1)(r−1). ASPP concatenates parallel rates.
~~~

### Loss and optimization
For classification, cross-entropy is L_CE=−Σ_k y_k log p_k, where p=softmax(z). Dense prediction often combines cross-entropy with overlap loss (Dice/IoU). Detection uses task-specific classification, objectness and localization losses. Select losses to match annotation type and class imbalance; state all coefficients.

## 4. Why it works
Multi-scale context without proportionally reducing feature resolution; large dilation rates can create gridding effects and require output-stride choices.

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
Chen et al., Rethinking Atrous Convolution for Semantic Image Segmentation, arXiv 2017 / IEEE TPAMI 2018.

## 9. Research notes
This page describes the core idea, not every version in the model family. Read the cited paper and inspect the local implementation/configuration before claiming exact reproduction. Compare against a simple baseline and perform ablations of the central architectural component.

---
*Theory guide for study and reproducible experimentation. The accompanying implementation may be an educational variant rather than a byte-for-byte reproduction of the original paper.*
