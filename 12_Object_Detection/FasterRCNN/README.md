# Faster R-CNN — Complete Two-Stage Architecture

Faster R-CNN is a two-stage object detector. The first stage proposes likely object regions using a Region Proposal Network (RPN). The second stage extracts a fixed-size feature for each proposal, classifies it, and refines its bounding box.

## Architecture diagram

```mermaid
flowchart TD
 I["Input image"] --> BB["Backbone CNN"]
 BB --> FM["Shared feature map"]
 FM --> RPN["Region Proposal Network"]
 RPN --> A["Anchor objectness scores + box deltas"]
 A --> DEC["Decode anchors and clip boxes"]
 DEC --> FILTER["Top-K selection + NMS"]
 FILTER --> ROIS["Region proposals (RoIs)"]
 FM --> ROI["RoI Align / RoI Pooling"]
 ROIS --> ROI
 ROI --> V["Fixed-size region feature"]
 V --> HEAD["Fully connected / convolutional RoI head"]
 HEAD --> CLS["Object class scores"]
 HEAD --> REG["Class-specific or class-agnostic box refinement"]
 CLS --> OUT["Final detections"]
 REG --> OUT
```

## Backbone feature extractor

A CNN backbone processes the complete image once and creates a shared feature map. The feature map contains spatially organized visual information. The RPN and second-stage detector both use this shared representation, avoiding the need to run a separate CNN for every proposal.

## Region Proposal Network

The RPN slides a small network over the shared feature map. At each location, it predicts objectness (object versus background) and bounding-box adjustments for a set of anchor boxes with different scales and aspect ratios. The predicted offsets refine anchors toward likely objects.

Proposals are decoded into image coordinates, clipped to image boundaries, ranked, and filtered. Non-maximum suppression removes highly overlapping proposals. A top-K set of regions is retained for the second stage.

## RoI feature extraction

Each proposed region has a different size. RoI Pooling or RoI Align converts each region into a fixed spatial feature size so it can be processed by a shared detection head. RoI Align avoids the coarse coordinate quantization used by RoI Pooling and is often preferred when precise alignment matters.

## Second-stage detection head

The fixed-size RoI feature is passed through a region head. The head predicts a class distribution (including background) and bounding-box refinement. Depending on the implementation, box regression may be class-specific or class-agnostic. The final scores and refined boxes are filtered to produce detections.

## Training flow

Faster R-CNN trains the RPN and second-stage detector with classification and box-regression objectives. In common implementations, proposals are sampled for training and matched to ground-truth boxes using IoU thresholds. The exact sampling and loss configuration vary.

## Why two stages?

The RPN narrows the search to a manageable set of likely object regions. The second stage spends more computation on those regions, enabling detailed region-level classification and box refinement. This is structurally different from one-stage detectors such as SSD and YOLO, which predict boxes and classes densely in one detection stage.

## Implementation note

Backbone, anchor sizes, aspect ratios, proposal limits, RoI operator, and box-head design are configurable. Inspect `model.py` and configuration files to identify the exact detector variant.
