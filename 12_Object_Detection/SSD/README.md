# SSD — Single Shot MultiBox Detector

SSD is a one-stage detector that predicts object classes and bounding-box offsets from several feature maps in one network pass. Its multi-resolution prediction design allows different feature-map scales to specialize in objects of different sizes.

## Architecture diagram

```mermaid
flowchart TD
 I["Input image"] --> B["Backbone CNN (e.g., VGG-style)"]
 B --> F1["Early feature map: high resolution"]
 B --> F2["Intermediate feature map"]
 B --> F3["Deep feature map"]
 B --> X["Additional convolutional feature layers"]
 X --> F4["Lower-resolution feature map"]
 X --> F5["Coarse feature map"]
 F1 --> H1["3×3 predictor: class scores + box offsets"]
 F2 --> H2["3×3 predictor: class scores + box offsets"]
 F3 --> H3["3×3 predictor: class scores + box offsets"]
 F4 --> H4["3×3 predictor: class scores + box offsets"]
 F5 --> H5["3×3 predictor: class scores + box offsets"]
 H1 --> M["Concatenate all scale predictions"]
 H2 --> M
 H3 --> M
 H4 --> M
 H5 --> M
 M --> DEC["Decode offsets relative to default boxes"]
 DEC --> NMS["Confidence threshold + NMS"]
 NMS --> O["Final detections"]
```

## Backbone

The backbone extracts progressively more semantic features. Early maps retain high spatial resolution and can localize small objects. Later maps have lower resolution but stronger semantic information. The original SSD300 uses a VGG-derived backbone with modifications, then appends extra convolutional layers to create additional feature scales.

## Extra feature layers

After the backbone, additional convolutional blocks progressively reduce spatial dimensions. Each selected feature map becomes a prediction source. This is important: SSD does not make all predictions from one final map. It predicts from multiple resolutions so the detector can cover a range of object sizes.

## Default boxes and prediction heads

At each spatial position of each selected feature map, SSD defines several default boxes with different scales and aspect ratios. A small 3×3 convolutional predictor produces:
- class confidence scores for each default box;
- coordinate offsets that adjust the default box toward the target object.

The number of default boxes per position depends on the feature level and chosen aspect ratios. The raw predictions from all feature maps are concatenated.

## Box decoding and post-processing

Predicted offsets are decoded relative to the corresponding default boxes to obtain image-space bounding boxes. Confidence thresholds remove weak candidates. NMS suppresses highly overlapping boxes for the same class, leaving the final detections.

## Why multi-scale heads matter

Small objects need fine spatial grids because a coarse feature map may not contain enough location detail. Large objects can be detected from coarser maps with larger receptive fields. SSD assigns different default-box scales to different feature-map levels, combining these detections in one forward pass.

## SSD300 and SSD512

The number refers to the nominal input image size. Changing input resolution affects feature-map dimensions and the number of candidate boxes. It does not change the central SSD principle of multi-scale default-box predictions.

## Implementation note

The backbone, feature-map sources, default-box scales/aspect ratios, and predictor channels must match in code. Check `model.py` before assuming a particular SSD configuration.
