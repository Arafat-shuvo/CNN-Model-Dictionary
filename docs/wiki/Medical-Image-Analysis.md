# Medical Image Analysis

Medical image analysis applies computer vision to modalities such as MRI, CT, ultrasound, X-ray and microscopy. Segmentation is a common task: the model assigns anatomical or pathological labels to image pixels or voxels.

## 2D images versus 3D volumes

A 2D image tensor is commonly represented as `(B, C, H, W)`. A 3D volume is commonly represented as `(B, C, D, H, W)`.

**2D models** process slices independently. They usually require less GPU memory and can use more slices per batch, but may miss continuity between adjacent slices.

**3D models** use volumetric convolutions and can learn context across depth, height and width. They require substantially more memory and computation.

## Architectures in this repository

### 2D U-Net

Applies a U-Net-style encoder-decoder to individual slices. It is useful when memory is limited or the task is naturally slice-based. Patient-level splitting is essential when multiple slices come from the same scan.

### 3D U-Net

Uses 3D convolutions and volumetric skip connections. It can learn spatial relationships across slices, but patch size, voxel spacing and GPU memory strongly affect the design.

### V-Net

A volumetric encoder-decoder that uses residual-style convolutional stages. Its original work introduced a Dice-based objective for volumetric segmentation.

### DenseUNet

The name refers to multiple related designs. Dense connectivity concatenates earlier feature maps into later layers. Some variants integrate dense blocks into U-shaped networks or use modality-specific branches. Cite the exact paper and inspect the implementation before describing a particular DenseUNet as canonical.

### nnU-Net

nnU-Net is a self-configuring segmentation framework, not one fixed network topology. It analyzes dataset properties and configures preprocessing, resampling, network dimensionality, patch size, training and post-processing. Its network is commonly U-Net-like, but the pipeline is a central contribution.

## Medical-image preprocessing

Document all preprocessing because it can materially change results:

- Modality order and channel meaning.
- Image orientation and voxel spacing.
- Resampling target and interpolation method.
- Intensity clipping and normalization.
- Cropping and foreground handling.
- Patch size and sampling policy.
- Label mapping and treatment of uncertain labels.

Use nearest-neighbour interpolation for categorical segmentation masks. Continuous image intensities generally use an appropriate continuous interpolation method.

## Data leakage and splitting

Split data at the patient or subject level before extracting slices, patches or augmented samples. If scans from the same patient appear in both training and test sets, performance can be inflated by leakage.

When possible, evaluate on an external site or dataset to examine generalization across scanners, protocols and populations.

## Metrics

Common segmentation metrics include:

- Dice coefficient and IoU for overlap.
- Sensitivity/recall for missed target regions.
- Precision for false-positive control.
- HD95 or Hausdorff distance for boundary discrepancy.

Report per-class results and define the aggregation level (slice, volume or patient). Explain how empty ground-truth or prediction cases are handled.

## Responsible research

A high test score does not establish clinical utility. Assess domain shift, subgroup performance, calibration, failure cases and uncertainty. Medical AI outputs should not be treated as autonomous diagnoses; clinical use requires appropriate independent validation, regulatory compliance and qualified oversight.

Next: [Training and Evaluation](Training-and-Evaluation.md).
