# YOLO — Complete Object Detection Architecture

YOLO is a family of one-stage object detectors. A single forward pass extracts image features and predicts object locations and categories from one or more feature-map scales. The exact backbone, neck, head, and prediction format depend on the YOLO generation; this guide shows the common modern anchor-free/multi-scale design and explains where versions differ.

## High-level architecture

```mermaid
flowchart TD
 I["Input image: resize / normalize"] --> B["Backbone: convolutional feature extraction"]
 B --> F3["Feature map at fine resolution"]
 B --> F4["Feature map at medium resolution"]
 B --> F5["Feature map at coarse resolution"]
 F3 --> N["Neck: FPN / PAN-style multi-scale fusion"]
 F4 --> N
 F5 --> N
 N --> H3["Detection head: fine scale"]
 N --> H4["Detection head: medium scale"]
 N --> H5["Detection head: coarse scale"]
 H3 --> D["Decode box coordinates + class scores"]
 H4 --> D
 H5 --> D
 D --> POST["Confidence filtering / NMS (version-dependent)"]
 POST --> O["Final boxes, labels, confidence"]
```

## Backbone

The backbone transforms pixels into feature maps. Early layers detect edges and textures; deeper stages combine them into object parts and semantic patterns. YOLO versions use different backbone blocks: early versions used Darknet convolutional stacks, while later versions introduced CSP-style feature paths, C2f-like blocks, or other efficient designs. The backbone usually produces feature maps at several strides, such as fine, medium, and coarse resolutions.

## Neck: multi-scale feature fusion

Objects appear at different sizes. Fine-resolution features preserve small-object location but have weaker semantics. Coarse features contain stronger semantic information but less spatial detail. A feature pyramid network (FPN) commonly sends deep features upward and merges them with shallower features. A path aggregation network (PAN) adds bottom-up fusion so localization information can travel back toward deeper levels. The fused maps are passed to detection heads.

## Detection head

Each head predicts outputs at one feature-map scale. In anchor-based designs, predictions refine predefined anchor boxes. In anchor-free designs, the head predicts box distances or coordinates relative to feature locations. Modern decoupled heads may use separate branches for box regression and classification; some generations also have objectness or distribution-based regression outputs. These details are version-specific.

## Prediction and post-processing

The model converts raw head outputs into image-space boxes and class scores. Confidence filtering removes weak candidates. Non-maximum suppression (NMS) or a version-specific alternative suppresses duplicate boxes that overlap strongly. The remaining detections are returned as bounding boxes, class labels, and confidence values.

## Training objectives

YOLO training commonly combines localization loss, classification loss, and sometimes objectness loss. Box losses may use IoU-family objectives; some versions use distribution focal loss or related regression formulations. Label assignment, loss weighting, and NMS are not identical across YOLO versions.

## Important version warning

“YOLO” is not one fixed architecture. YOLOv1, YOLOv3, YOLOv5, YOLOv8, YOLO11, and other branches differ in backbone blocks, anchor strategy, head design, loss, and post-processing. This README is a family-level explanation. Record the exact version in code and experiments.

## Implementation note

Inspect `model.py` for the selected YOLO version, feature strides, anchor configuration (if any), head outputs, and post-processing.
