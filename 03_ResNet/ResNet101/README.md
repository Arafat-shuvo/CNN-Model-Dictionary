# ResNet101 — Complete Architecture

ResNet101 follows the same bottleneck-based residual design as ResNet50 but repeats substantially more bottleneck blocks, particularly in its third stage. This creates a deeper feature hierarchy while preserving the same four-stage channel progression.

## Architecture diagram

```mermaid
flowchart TD
 A["Input: 224×224×3"] --> STEM["Stem: 7×7 Conv 64, stride 2 + BN + ReLU"]
 STEM --> MP["3×3 MaxPool, stride 2"]
 MP --> S1["Stage 1: 3 Bottleneck blocks; 256 channels"]
 S1 --> S2["Stage 2: 4 Bottleneck blocks; 512 channels"]
 S2 --> S3["Stage 3: 23 Bottleneck blocks; 1024 channels"]
 S3 --> S4["Stage 4: 3 Bottleneck blocks; 2048 channels"]
 S4 --> GAP["Global average pooling"]
 GAP --> FC["Linear classifier"]
```

## Bottleneck block

```mermaid
flowchart LR
 X["Input x"] --> A["1×1 Conv: channel reduction"]
 A --> B["BatchNorm + ReLU"]
 B --> C["3×3 Conv: spatial feature extraction"]
 C --> D["BatchNorm + ReLU"]
 D --> E["1×1 Conv: channel expansion"]
 E --> F["BatchNorm"]
 X --> SK["Identity / projection shortcut"]
 F --> ADD["Add residual and shortcut"]
 SK --> ADD
 ADD --> OUT["ReLU"]
```

The 1×1 reduction controls the width of the expensive spatial operation. The 3×3 convolution learns local spatial features. The 1×1 expansion returns to the block's output channel width. The shortcut carries the input directly or projects it to the correct dimensions. The two paths are added before activation.

## Stage-by-stage explanation

The stem is a 7×7 stride-2 convolution, BatchNorm, ReLU, and 3×3 stride-2 max-pooling. The residual stages use bottleneck counts of 3, 4, 23, and 3. Their output channel widths are 256, 512, 1024, and 2048. The first block in a stage performs any required spatial downsampling and channel projection; the other blocks preserve the stage shape.

The third stage is especially deep, with 23 bottleneck blocks. This allows many successive transformations at the same spatial scale before the final stage. Global average pooling converts the final feature map into a vector, and a fully connected layer produces class logits.

## ResNet101 versus ResNet50

The bottleneck structure and channel schedule are shared. The main change is the number of repeated blocks: ResNet101 has a much deeper third stage. This increases representational depth and resource requirements, but the residual shortcuts help optimization in the deeper stack.

## Implementation note

This is the common ImageNet ResNet101 layout with bottleneck expansion factor 4. Verify downsampling stride placement and normalization details in the implementation.
