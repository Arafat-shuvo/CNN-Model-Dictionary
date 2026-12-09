# Object Detection Architectures

Object detection predicts both object categories and their locations. A detector typically outputs bounding boxes, class scores, and confidence scores. The central architectural distinction in this folder is between one-stage detection and two-stage region-based detection.

## YOLO

YOLO (You Only Look Once) is a one-stage detector. A backbone extracts hierarchical image features, a neck combines features from different resolutions, and detection heads predict bounding boxes and class scores directly from feature maps. Modern YOLO-family designs commonly use multi-scale feature fusion so small, medium, and large objects can be detected at different feature resolutions.

The detection head converts dense feature-map predictions into candidate boxes and class probabilities. Training losses typically combine localization, objectness/confidence, and classification terms, although exact formulations vary by YOLO generation. Post-processing such as non-maximum suppression is often used to remove overlapping duplicate detections.

**Flow:** Image → Backbone → Multi-scale neck / feature fusion → Detection heads → Candidate boxes and scores → Post-processing.

YOLO is a family, not one fixed architecture. Backbone, neck, head, label assignment, loss, and post-processing vary significantly across versions.

## SSD

SSD (Single Shot MultiBox Detector) is also a one-stage detector. It predicts class scores and box offsets from multiple feature maps at different resolutions. Higher-resolution feature maps are useful for smaller objects, while lower-resolution, semantically stronger maps contribute detections for larger objects.

Each feature-map location uses a set of default (anchor) boxes with different scales and aspect ratios. Small convolutional predictors estimate class confidence and bounding-box offsets relative to these defaults. Predictions from all feature maps are combined and filtered.

**Flow:** Image → Backbone feature maps → Extra multi-scale feature layers → Default-box class and offset predictors → Decode boxes → Non-maximum suppression.

## Faster R-CNN

Faster R-CNN is a two-stage detector. A backbone first creates a feature map. A Region Proposal Network (RPN) slides over this feature map and predicts objectness and box refinements for anchor boxes, generating candidate regions. Region proposals are selected and passed to RoI pooling or RoI Align, which converts each proposed region into a fixed-size feature representation. A second-stage head classifies each region and refines its bounding box.

**Flow:** Image → Backbone feature map → RPN proposals → RoI Align / pooling → Region classifier + box regressor → Final detections.

The RPN and detection head share backbone features, which makes proposal generation more integrated than earlier external proposal pipelines.

## Architectural comparison

| Model | Detection pipeline | Where predictions come from | Main architectural distinction |
|---|---|---|---|
| YOLO | One-stage | Dense predictions from multi-scale detection heads | Direct end-to-end box and class prediction; design varies by version |
| SSD | One-stage | Default-box predictors on multiple feature maps | Explicit multi-resolution default-box prediction |
| Faster R-CNN | Two-stage | RPN proposals followed by RoI-based classification/refinement | Separates region proposal from final region classification |

## Important terms

A backbone extracts features. A neck fuses feature maps across scales. A head predicts task outputs. An anchor/default box is a predefined reference box whose coordinates are adjusted by the network. IoU measures overlap between predicted and reference boxes. Non-maximum suppression removes redundant overlapping predictions. mAP is a common detection metric and should be reported with its IoU threshold and evaluation protocol.

**Repository note:** Current subfolders: FasterRCNN, SSD, and YOLO. The exact YOLO generation and the anchor configuration for each detector must be read from the implementation; the family name alone does not specify them.
