# Training and Evaluation

A reliable model comparison depends on the full experimental protocol, not only the architecture name.

## Experiment workflow

1. Define the task, target labels and independent data unit.
2. Create train, validation and test splits before augmentation or patch extraction.
3. Inspect class balance, image dimensions, label quality and possible duplicates.
4. Define preprocessing using training data only where statistics are learned.
5. Build a simple baseline and verify input/output tensor shapes.
6. Train using a documented configuration.
7. Select checkpoints using validation data only.
8. Evaluate once on the held-out test set.
9. Repeat with multiple random seeds when feasible.
10. Record errors, limitations and compute cost.

## Configuration to record

| Area | Record |
|---|---|
| Data | Dataset version, split IDs, class mapping |
| Preprocessing | Resize/resample, normalization, augmentation |
| Model | Architecture, version, depth/width, initialization |
| Optimization | Optimizer, learning rate, scheduler, weight decay |
| Training | Batch size, epochs, early stopping, seed |
| Compute | GPU, CPU, RAM, framework and CUDA versions |
| Evaluation | Metrics, thresholds, aggregation and checkpoint rule |

## Learning rate and optimizer

The learning rate controls the size of parameter updates. A rate that is too high may cause unstable training; one that is too low may make progress very slow. Test a small, justified range and record the schedule.

Common optimizers include SGD with momentum and AdamW. No optimizer is universally best. Compare them under a controlled protocol rather than changing the optimizer and several other settings simultaneously.

## Classification metrics

- **Accuracy:** fraction of all predictions that are correct.
- **Precision:** fraction of predicted positives that are correct.
- **Recall / sensitivity:** fraction of actual positives that are found.
- **F1-score:** harmonic mean of precision and recall.
- **Macro-F1:** unweighted mean of per-class F1 scores.
- **Confusion matrix:** summarizes true versus predicted classes.
- **ROC-AUC:** ranking performance across thresholds; use suitable multiclass/multilabel definitions.

For imbalanced datasets, accuracy alone can hide poor minority-class performance.

## Segmentation metrics

- **Dice:** overlap measure, common in medical segmentation.
- **IoU:** intersection divided by union.
- **Sensitivity:** proportion of reference-positive pixels/voxels recovered.
- **Precision:** proportion of predicted-positive pixels/voxels that are correct.
- **HD95:** 95th percentile of surface distances, reflecting boundary error while reducing sensitivity to extreme outliers compared with maximum Hausdorff distance.

State whether metrics are computed per image, per class, per volume or globally.

## Detection metrics

Report AP per class and mAP with the exact IoU threshold convention. Also report recall, object-size breakdowns, confidence threshold, NMS settings and inference latency.

## Efficiency measurements

For a meaningful efficiency comparison, report:

- Number of parameters.
- FLOPs or MACs and the counting convention.
- Input shape and batch size.
- Inference latency and whether warm-up is used.
- Peak GPU memory.
- Hardware and software versions.

## Reproducibility checklist

- [ ] Fixed and documented dataset split.
- [ ] No patient/subject leakage.
- [ ] Fixed random seeds where possible.
- [ ] Saved configuration and environment versions.
- [ ] Validation-only checkpoint selection.
- [ ] Test set used only for final evaluation.
- [ ] Per-class metrics and error analysis included.
- [ ] Multiple runs or uncertainty estimates where feasible.
- [ ] Code, preprocessing and model version identified.

A reported result should be reproducible from the documented setup, not just from the architecture name.
