# Segmentation Architectures

Semantic segmentation assigns a class label to each pixel. Unlike classification, which produces an image-level prediction, segmentation must preserve spatial information and produce a dense output mask.

## Encoder-decoder pattern

A common segmentation network has two paths:

- **Encoder:** progressively reduces spatial resolution while learning increasingly abstract features.
- **Decoder:** restores spatial resolution and combines deep context with earlier spatial detail.

Skip connections transfer high-resolution encoder features to matching decoder stages.

## Architectures

### FCN

Fully Convolutional Networks replace dense classification layers with convolutional prediction layers and upsampling. FCN established an end-to-end approach to dense semantic prediction.

### U-Net

U-Net uses a contracting encoder and expanding decoder. Skip connections concatenate encoder features with decoder features at corresponding resolutions. This combines semantic context with fine localization information.

### U-Net++

U-Net++ introduces nested, often densely connected skip pathways. Intermediate decoder nodes progressively transform encoder features before they are fused at deeper decoder stages. The design aims to reduce the semantic gap between encoder and decoder features.

### Attention U-Net

Attention U-Net uses attention gates to filter skip features before fusion. The gates use contextual information from the decoder to emphasize spatially relevant regions. Attention does not guarantee improved performance; it should be evaluated against a matched baseline.

### ResUNet

ResUNet combines U-Net-style multi-scale encoder-decoder structure with residual blocks. Residual learning can support optimization of deeper feature stages.

### DeepLabV3

DeepLabV3 uses atrous (dilated) convolution to expand the receptive field without reducing feature-map resolution at the same rate. Its Atrous Spatial Pyramid Pooling (ASPP) module captures context at multiple dilation rates.

## Output and loss

The final layer produces per-pixel class logits. For binary segmentation, a sigmoid-based output is common; for mutually exclusive multi-class segmentation, softmax is common.

Dice overlap is:

`Dice = 2 × |Prediction ∩ GroundTruth| / (|Prediction| + |GroundTruth|)`

Intersection over Union is:

`IoU = |Prediction ∩ GroundTruth| / |Prediction ∪ GroundTruth|`

Dice and IoU are related but not identical. State whether metrics are computed per image, per class, per volume or globally, and explain how absent classes are handled.

## Practical comparison

| Architecture | Main feature | Consideration |
|---|---|---|
| FCN | Fully convolutional dense prediction | Basic upsampling may produce coarse boundaries |
| U-Net | Encoder-decoder with skip concatenation | Strong, clear baseline |
| U-Net++ | Nested skip pathways | More complex and potentially heavier |
| Attention U-Net | Attention-gated skip features | Additional parameters and design choices |
| ResUNet | Residual blocks in U-shaped network | Block type and fusion vary by implementation |
| DeepLabV3 | Atrous convolution + ASPP | Output stride and dilation affect detail and compute |

## Segmentation data checklist

- Ensure image and mask alignment.
- Use nearest-neighbour interpolation for categorical masks.
- Preserve label IDs during preprocessing.
- Split by the independent unit (patient, subject, site) before extracting slices or patches.
- Report per-class metrics and inspect boundary errors.
- Keep the test set untouched during model selection.

Continue with [Medical Image Analysis](Medical-Image-Analysis.md) for volumetric and biomedical considerations.
