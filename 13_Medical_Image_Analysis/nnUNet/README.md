# nnU-Net — Complete Architecture and Self-Configuring Pipeline

nnU-Net is not a single fixed neural-network architecture. It is a self-configuring segmentation framework that analyzes a dataset and configures preprocessing, network dimensionality, patch size, training, inference, and post-processing. Its network is commonly U-Net-like, but the main contribution is the automated end-to-end pipeline.

## Pipeline diagram

```mermaid
flowchart TD
 D["Dataset: images + segmentation labels"] --> FP["Dataset fingerprint"]
 FP --> PP["Preprocessing configuration"]
 FP --> PLAN["Experiment planning"]
 PP --> RES["Target spacing / resampling"]
 PP --> NORM["Intensity normalization"]
 PP --> CROP["Cropping / foreground handling"]
 PLAN --> DIM["Choose 2D / 3D full-resolution / cascade"]
 PLAN --> PATCH["Patch size + batch size + network topology"]
 RES --> TRAIN["Training pipeline"]
 NORM --> TRAIN
 CROP --> TRAIN
 PATCH --> TRAIN
 DIM --> TRAIN
 TRAIN --> NET["U-Net-based segmentation network"]
 NET --> VAL["Validation and model selection"]
 VAL --> POST["Determine post-processing"]
 POST --> INF["Inference on new scan"]
 INF --> SEG["Final segmentation"]
```

## Dataset fingerprint

The framework inspects dataset properties such as image dimensions, voxel spacing, intensity characteristics, number of modalities, label distribution, and available hardware constraints. These properties help determine an appropriate configuration rather than relying on one manually selected network setup.

## Preprocessing

The pipeline can resample images to a target voxel spacing, normalize intensities, crop to the non-zero image region, and prepare labels consistently. The exact normalization method depends on the modality and dataset statistics. Preprocessing is part of the experiment definition and must be retained for inference.

## Configuration planning

nnU-Net plans one or more configurations based on image geometry and hardware. Common configurations include 2D, 3D full-resolution, and cascade-style 3D approaches. The framework selects patch size, batch size, network topology, pooling schedule, and other training settings. The goal is to fit useful volumetric context within available memory.

## Network architecture

The core segmentation network is generally a U-Net-like encoder–decoder. The encoder applies convolutional blocks and downsampling to learn context; the decoder upsamples and fuses same-resolution encoder features through skip connections. The dimensionality can be 2D or 3D depending on the chosen plan. Convolution kernel sizes and pooling strides may be anisotropic when voxel spacing is anisotropic.

## Training and inference

The training pipeline uses a configured loss, data augmentation, sampling strategy, optimizer, schedule, and validation procedure. At inference, the same preprocessing is applied. Large volumes may be segmented with overlapping sliding-window patches; predictions are blended and converted back to the original geometry. Post-processing may be selected using validation data.

## Why nnU-Net is different

A manually built U-Net fixes architecture and preprocessing decisions in advance. nnU-Net systematically adapts these decisions to dataset geometry, modalities, and hardware. Therefore, two datasets can produce different nnU-Net configurations even though both use the same framework.

## Reproducibility requirements

Save the dataset fingerprint, generated plans, configuration, preprocessing settings, training configuration, checkpoint, and post-processing rules. Without these, “nnU-Net” alone does not uniquely identify the trained pipeline.

## Implementation note

This README describes the nnU-Net framework. Confirm whether this repository implements nnU-Net v1, nnU-Net v2, or a simplified educational approximation. A short custom `model.py` should not be described as the complete self-configuring framework unless it includes the planning and preprocessing pipeline.
