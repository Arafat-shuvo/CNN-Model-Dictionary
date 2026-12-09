# Object Detection

Object detection predicts both **what** objects are present and **where** they are located. A detector typically outputs class scores and bounding boxes.

## Bounding boxes

A box may be represented as `(x_min, y_min, x_max, y_max)` or as center coordinates and width/height. Always document the coordinate convention and whether coordinates are normalized.

Intersection over Union (IoU) measures overlap between a predicted box and a ground-truth box:

`IoU = Area(Intersection) / Area(Union)`

Non-Maximum Suppression (NMS) removes highly overlapping predictions, usually keeping the highest-scoring box in a group.

## One-stage and two-stage detectors

**One-stage detectors** predict boxes and classes directly from feature maps in one detection pipeline. They are designed for efficient inference.

**Two-stage detectors** first propose candidate regions and then classify/refine those regions. This separates proposal generation from final object classification and localization.

## YOLO

YOLO is a family of one-stage detectors. Across versions, the network predicts object locations and class information using dense feature-map predictions. Modern versions often use multi-scale feature fusion and different backbone/neck/head designs.

The name YOLO covers many versions; there is no single universal YOLO architecture. Always state the exact version and implementation.

## SSD

Single Shot MultiBox Detector (SSD) predicts class scores and box offsets from multiple feature-map scales. Earlier/high-resolution maps can help detect smaller objects, while deeper maps provide stronger semantic context.

## Faster R-CNN

Faster R-CNN is a two-stage detector. A Region Proposal Network (RPN) proposes candidate object regions. The detector head then classifies proposals and refines their bounding boxes. Region-of-interest operations align proposal features for the second stage.

## Comparison

| Detector | Type | Main design | Typical consideration |
|---|---|---|---|
| YOLO | One-stage | Dense object predictions | Version-dependent speed/accuracy trade-off |
| SSD | One-stage | Multi-scale feature-map predictions | Small-object performance depends on feature resolution |
| Faster R-CNN | Two-stage | RPN followed by region classification/refinement | More complex pipeline and often higher latency |

## Evaluation

Mean Average Precision (mAP) summarizes precision-recall performance across classes and specified IoU thresholds. Always state the evaluation convention, such as mAP at a single IoU threshold or averaged over a range.

Also inspect per-class AP, recall, false positives, missed detections, object-size performance and inference speed. Report input resolution and hardware.

## Practical notes

- Use the exact detector version in your report.
- Match box coordinate formats and label mappings.
- Apply geometric augmentations consistently to images and boxes.
- Check NMS settings and confidence thresholds.
- Avoid data leakage between related images, videos or subjects.

Next: [Training and Evaluation](Training-and-Evaluation.md).
