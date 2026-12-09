# nnU-Net

> **Category:** Medical Image Analysis  
> **Purpose:** Biomedical image segmentation and reproducible research

## 1. Theory and motivation
A self-configuring biomedical segmentation framework. It fingerprints the dataset and adapts preprocessing, resampling, patch size, network configuration, training and postprocessing to the dataset and available GPU memory.

## 2. Architecture and workflow
A self-configuring biomedical segmentation framework. It fingerprints the dataset and adapts preprocessing, resampling, patch size, network configuration, training and postprocessing to the dataset and available GPU memory.

A medical image may be 2D (N,C,H,W) or volumetric (N,C,D,H,W). The network transforms image intensities into semantic feature maps and outputs pixel/voxel class logits. Preprocessing is part of the method: orientation, spacing, resampling, intensity normalization, cropping and label mapping must be documented.

## 3. Mathematical foundations

### Convolution
~~~text
Y[i,j,o] = b[o] + Σ_cΣ_uΣ_v K[u,v,c,o]X[iS+u−P,jS+v−P,c]
H_out = floor((H+2P−K_h)/S)+1
W_out = floor((W+2P−K_w)/S)+1
~~~
For 3D convolution, include a depth coordinate and kernel dimension.

### Model-specific formulation
~~~text
Configuration C*=A(dataset fingerprint, hardware memory, heuristic rules). The framework is not one fixed network equation: it selects a suitable U-Net configuration and training pipeline from the dataset properties.
~~~

### Segmentation objective
For class c, soft Dice is
~~~text
Dice_c = (2Σ_i p_ic g_ic + ε)/(Σ_i p_ic + Σ_i g_ic + ε)
L_Dice = 1 − (1/C)Σ_c Dice_c
L_total = λ_D L_Dice + λ_CE L_CE
~~~
where p is predicted probability, g is one-hot ground truth and ε stabilizes division. State whether background is included, how empty classes are handled, and whether reduction is per-image or global.

## 4. Why it is useful
A strong reproducible medical segmentation baseline because it standardizes many design decisions. Dataset formatting, correct patient-level splits and version reporting remain essential.

## 5. Strengths and limitations
- **Strength:** supports systematic biomedical segmentation and meaningful baseline comparisons.
- **Limitations:** performance is sensitive to scanner/domain shift, annotation quality, class imbalance and data leakage.
- **Clinical caution:** segmentation metrics do not by themselves establish clinical safety or utility.

## 6. Medical imaging implementation checklist
1. Split by patient before creating slices, patches or augmented copies.
2. Preserve and verify image orientation, voxel spacing and affine metadata.
3. Resample images and labels consistently; use nearest-neighbor interpolation for categorical masks.
4. Fit normalization statistics on training data only.
5. Track patch sampling and foreground oversampling.
6. Save label definitions, preprocessing configuration, random seed and checkpoint.
7. Evaluate per patient and per class; include physical-space metrics where relevant.

## 7. Evaluation protocol
Report Dice, IoU, sensitivity, specificity and per-class performance. For boundary-sensitive applications add HD95 or surface Dice. Use patient-level cross-validation where sample size permits; report mean ± standard deviation and confidence intervals when feasible. Keep the test set untouched during model selection.

## 8. Reference
Isensee et al., nnU-Net: a self-configuring method for deep learning-based biomedical image segmentation, Nature Methods 2021.

## 9. Research notes
This page describes the central concept, not every published variant. Cite the exact paper/version used and inspect the local implementation before claiming reproduction. Include ablations for the central component and compare with a strong, well-tuned U-Net baseline.

---
*Theory guide for study and reproducible experiments. This documentation does not imply that the model implementation has been tested or clinically validated.*
