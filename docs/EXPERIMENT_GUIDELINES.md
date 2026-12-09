# Experiment Guidelines

For fair architecture comparisons, keep the following consistent and report every deviation:

1. **Data:** publish dataset source, version, class mapping, preprocessing, and license.
2. **Splits:** prevent leakage. For medical data, split by patient, not by slice or image.
3. **Input:** report image size, channels, normalization, and augmentation.
4. **Training:** report optimizer, learning rate, scheduler, batch size, epochs, weight decay, and early stopping.
5. **Randomness:** set and report seeds; repeat experiments when compute permits.
6. **Metrics:** report task-appropriate metrics. For imbalanced segmentation include per-class Dice/IoU and macro averages.
7. **Compute:** report hardware, software versions, training time, and parameter count.
8. **Evaluation:** select checkpoints using validation data; keep the test set untouched until final evaluation.
9. **Artifacts:** record configuration and checkpoint hashes; do not commit large datasets or private patient information.

A single run is not evidence that one architecture is universally better. Compare uncertainty and failure cases, not accuracy alone.
