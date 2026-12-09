# 13. Medical Image Analysis Architectures

> Models: 2D U-Net · 3D U-Net · V-Net · nnU-Net · DenseUNet

## Overview
Medical image analysis often segments organs, lesions or anatomical structures from CT, MRI and other scans. Models must handle limited labels, class imbalance, patient variation and spatial context. A high pixel score alone does not establish clinical reliability.

## Model comparison

| Model | Input | Main idea | Strength | Limitation / consideration |
|---|---|---|---|---|
| **2D U-Net** | Individual 2D slices | Encoder–decoder with skip connections | Lower memory use; straightforward training | Does not directly model full 3D context |
| **3D U-Net** | Volumes / 3D patches | 3D convolutions and volumetric skips | Learns inter-slice spatial context | High GPU-memory and data requirements |
| **V-Net** | 3D volumes | Volumetric residual-style network | Designed for 3D segmentation | Can be computationally demanding |
| **nnU-Net** | 2D/3D, selected by dataset configuration | Self-configuring preprocessing, architecture, training and inference pipeline | Strong standardized biomedical baseline | Full framework/pipeline, not one fixed network |
| **DenseUNet** | Often 2D in lightweight/reference variants | Dense feature connections in U-Net-like encoder/decoder | Feature reuse and information flow | Dense concatenation can increase activation memory |

## 2D vs 3D: the key decision
- **2D U-Net:** processes slices independently. It is easier to fit on a GPU, but may miss continuity between slices.
- **3D U-Net / V-Net:** process volumes or patches and learn volumetric structure, but need more memory and careful patch sampling.
- Choose based on voxel spacing, scan size, annotation quality and GPU memory—not because 3D simply sounds more advanced.

## nnU-Net clarification
The official nnU-Net is an automated segmentation framework that configures a pipeline for a dataset. A small educational model class named nnUNetBaseline should not be described as the complete official nnU-Net framework. Check this repository's nnUNet/README.md and model.py for the exact scope of its implementation.

## Evaluation and responsible use
Report Dice and IoU per structure, sensitivity, precision and boundary metrics such as Hausdorff distance where relevant. Use patient-level splits, external validation when possible, and document preprocessing, resampling, spacing and postprocessing. Inspect failure cases and subgroup performance. These models are research tools, not standalone clinical diagnoses.

## Repository implementation
Each model has a separate folder and model.py entry point. Confirm whether it expects 2D images, 3D volumes or patches, and set input channels and output classes accordingly.

## References
Ronneberger et al., *U-Net* (2015); Çiçek et al., *3D U-Net* (2016); Milletari et al., *V-Net* (2016); Isensee et al., *nnU-Net* (2021).
