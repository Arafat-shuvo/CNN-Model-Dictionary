# nnU-Net

> **Introduced:** 2021  
> **Directory:** 13_Medical_Image_Analysis/nnUNet

## 1. Motivation and core idea

nnU-Net is a self-configuring segmentation framework that adapts a U-Net pipeline to a dataset by analyzing image geometry, intensity and dataset properties.

## 2. Architecture and data flow

The framework configures preprocessing, target spacing, patch size, batch size, 2D/3D or cascaded configuration, architecture, training schedule and postprocessing. It is a methodology/pipeline rather than one fixed novel network topology.

Medical image inputs may be 2D images $X∈R^(C×H×W)$ or 3D volumes $X∈R^(C×D×H×W)$. C can encode modalities; spatial axes represent physical dimensions. Always record voxel spacing, orientation, modality order and preprocessing.

## 3. Mathematical foundations

### 3.1 Convolution

2D: $Y[k,i,j]=Σ_(c,u,v)W[k,c,u,v]X[c,i+u,j+v]$. 3D: $Y[k,d,h,w]=Σ_(c,t,u,v)W[k,c,t,u,v]X[c,d+t,h+u,w+v]$. Padding/stride determine output shape.

### 3.2 Model-specific mathematics

The central idea is dataset fingerprinting followed by rule-based configuration. For spacing $s=(s_x,s_y,s_z), resampling maps scans to a selected target spacing$; anisotropic spacing can motivate 2D kernels in early stages. Model selection and postprocessing are chosen from validation evidence.

### 3.3 Segmentation objective

Soft Dice loss: $L_Dice=1−(2Σ_i p_i y_i+ε)/(Σ_i p_i+Σ_i y_i+ε)$. Cross-entropy: $L_CE=−Σ_iΣ_c y_ic log(p_ic)$. A combined objective is $L=λL_CE+(1−λ)L_Dice$. State whether Dice is computed per class, per sample or globally; these choices produce different results.

## 4. Data preparation

1. Split by patient before extracting slices, patches or augmentations.
2. Verify modality order, image-mask alignment, voxel spacing and label mapping.
3. Fit intensity normalization on training data only; document clipping, resampling and orientation handling.
4. Use training-only augmentation; preserve valid label values with nearest-neighbor mask interpolation.
5. Document patch sampling and foreground/background sampling ratios.

## 5. Training and validation

Record optimizer, learning rate, scheduler, batch size, patch size, epochs, loss weights, seed and checkpoint-selection rule. Monitor per-class metrics and inspect empty/small target cases. Never select the final model using test performance.

## 6. Strengths and limitations

Strong reproducible baseline across many biomedical datasets; configuration and preprocessing decisions must be recorded, and nnU-Net is not a guarantee of best performance on every task.

## 7. Evaluation

Report per-class Dice and IoU, sensitivity, specificity, precision and HD95/Hausdorff distance where appropriate. State aggregation level (slice, volume, patient) and handling of absent classes. Include external validation when possible.

## 8. PyTorch implementation checklist

Use Conv2d/Conv3d consistently with the intended dimensionality. Assert input/output shapes and label ranges. Test a tiny batch, overfit a few samples as a debugging check, and verify inverse resampling maps predictions back to original image geometry. Keep preprocessing metadata with each prediction.

## 9. Clinical and research considerations

Check scanner/site domain shift, subgroup performance, calibration and failure cases. Avoid leakage from multiple scans of the same patient. These models are research tools, not autonomous diagnostic systems; clinical deployment requires independent validation and qualified oversight.

## 10. Primary reference

Isensee et al., nnU-Net: a self-configuring method for deep learning-based biomedical image segmentation (2021): https://www.nature.com/articles/s41592-020-01008-z

## 11. Suggested implementation files

- model.py — architecture
- preprocessing.py — spacing/intensity pipeline
- dataset.py — patient-level data loader
- losses.py — segmentation objectives
- train.py — training
- evaluate.py — metrics and export
- config.yaml — complete experiment configuration

> **Status:** This README explains the method and mathematics; it does not claim implementation code, trained weights or clinical validation are included.