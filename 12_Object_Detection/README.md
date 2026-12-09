# 12. Object Detection Architectures

> Models: YOLO · SSD · Faster R-CNN

## Overview
Object detection predicts both **what** objects are present and **where** they are, usually with a class label and bounding box for each detected object.

## Model comparison

| Model | Detector type | How it works | Main strength | Main trade-off |
|---|---|---|---|---|
| **YOLO** | One-stage | Predicts boxes and classes in a single network pass | Fast inference; popular for real-time use | Speed/accuracy depend on version and settings |
| **SSD** | One-stage | Predicts boxes at multiple feature-map scales using default/anchor boxes | Multi-scale detection with a direct design | Small-object performance can be challenging |
| **Faster R-CNN** | Two-stage | Region Proposal Network suggests regions; ROI head classifies/refines them | Strong region-based detection baseline | Usually slower and more computationally demanding |

## One-stage vs two-stage
- **One-stage (YOLO, SSD):** directly predicts object locations and classes. Often preferred for throughput or real-time inference.
- **Two-stage (Faster R-CNN):** first proposes candidate regions, then classifies and refines them. This can provide strong detection quality, often at higher inference cost.

## Which should you choose?
- **YOLO:** real-time applications, video streams and fast deployment experiments.
- **SSD:** learning one-stage multi-scale detection and comparing anchor-based designs.
- **Faster R-CNN:** research baselines where region proposals and detection quality are important.

## Evaluation metrics
Report mAP with the IoU threshold clearly stated (for example AP at IoU 0.50 and COCO-style AP averaged across thresholds). Also report precision, recall, per-class AP, latency and throughput. Use the same confidence and NMS settings when comparing models.

## Dataset and training checklist
Use a consistent split. Check bounding-box coordinates, resizing, class-index mapping and annotation quality. Apply augmentations to images and boxes together. Avoid leakage between images from the same video or subject.

## Repository implementation
Each model has a subfolder. YOLO may require the optional Ultralytics package, depending on the loader. Check each model.py and root requirements.txt before running.

## Important
Detection implementations and pretrained checkpoints differ across framework versions. Record exact model variant, library version, image size and inference settings.
