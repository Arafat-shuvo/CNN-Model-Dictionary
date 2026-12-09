# Medical Image Analysis Architectures

Medical image segmentation often works with MRI, CT, ultrasound, or microscopy data. Images may be 2D slices or 3D volumes, may contain multiple modalities, and may have strong class imbalance or small target structures. Architecture choice therefore affects not only feature extraction but also how spatial context is represented.

## 2D U-Net

2D U-Net processes each image slice using 2D convolutions. Its encoder reduces height and width while increasing channels; its decoder upsamples features and concatenates encoder features through skip connections. This preserves fine details while adding semantic context.

**Input:** [batch, channels, height, width].  
**Strength:** Lower memory demand and easier access to large slice datasets.  
**Limitation:** A slice-wise model does not directly learn continuity between adjacent slices unless neighboring slices are included as input channels or a separate context mechanism is added.

## 3D U-Net

3D U-Net extends the U-shaped encoder–decoder to volumetric data. Its convolutions, pooling, and upsampling operate across depth, height, and width. Skip connections transfer high-resolution volumetric features to the decoder. This allows the network to learn through-plane context and 3D structure.

**Input:** [batch, channels, depth, height, width].  
**Strength:** Learns volumetric continuity and 3D anatomy.  
**Limitation:** 3D feature maps and kernels require substantially more GPU memory and computation; patch-based training is common.

## V-Net

V-Net is a volumetric segmentation architecture designed around 3D convolutions and residual learning. Its encoder progressively reduces spatial dimensions while increasing feature channels. Residual blocks learn transformations that are added to shortcut features. The decoder upsamples volumetric features and combines them with corresponding encoder information. The original V-Net also introduced a Dice-based objective to address foreground/background imbalance in volumetric segmentation.

**Key distinction:** V-Net is a residual 3D encoder–decoder with a design and training objective tailored to volumetric segmentation.

## DenseUNet

DenseUNet combines U-shaped multi-scale encoding/decoding with dense connectivity. Within dense blocks, each layer receives the concatenated feature maps from earlier layers, encouraging feature reuse and gradient flow. Encoder and decoder paths provide multi-resolution context, while dense connections enrich the representations passed between stages. Exact DenseUNet designs vary across papers, so the implementation's block layout and skip strategy must be specified.

**Key distinction:** Dense feature concatenation is added to the U-Net-style multi-scale structure.

## nnU-Net

nnU-Net is not one fixed neural-network architecture. It is a self-configuring segmentation framework that analyzes dataset properties and derives a suitable pipeline. It configures preprocessing, target spacing, normalization, patch size, network topology, training schedule, and post-processing based on dataset fingerprints and hardware constraints. Its default network is commonly U-Net-like, but the contribution is the systematic configuration and training pipeline rather than a single novel block.

**Key distinction:** nnU-Net adapts the complete segmentation workflow to the dataset instead of representing one immutable model design.

## Architectural comparison

| Model | Dimensionality | Main feature design | What it learns or automates |
|---|---|---|---|
| 2D U-Net | 2D | Encoder–decoder with direct skip concatenation | In-plane image context |
| 3D U-Net | 3D | Volumetric encoder–decoder with skip connections | Context across depth, height, and width |
| V-Net | 3D | Residual volumetric encoder–decoder | 3D context with residual feature learning |
| DenseUNet | Usually 2D or 3D depending on variant | U-shaped paths with dense feature concatenation | Multi-scale context and repeated feature reuse |
| nnU-Net | Dataset-dependent 2D/3D configurations | Self-configured U-Net-based pipeline | Chooses preprocessing, training, and post-processing settings |

## Practical research considerations

Use patient-level splits so slices or scans from one patient cannot leak across training and test sets. For multi-modal MRI, define the modality order consistently and document missing-modality handling. Report Dice and IoU per class, not only a global average; small structures can be hidden by background-dominated metrics. For 3D models, document voxel spacing, patch size, and inference strategy. For nnU-Net, preserve its generated plans and configuration so experiments can be reproduced.

**Repository note:** Current subfolders: 2D_UNet, 3D_UNet, DenseUNet, VNet, and nnUNet. These descriptions explain the canonical concepts; inspect each `model.py` and configuration to identify the exact variant implemented here.
