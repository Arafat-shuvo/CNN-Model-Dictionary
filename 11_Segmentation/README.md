# Image Segmentation Architectures

Semantic segmentation assigns a class label to each pixel. Unlike image classification, which produces one label for an image, segmentation must preserve spatial information so the output mask aligns with the input image.

## U-Net

U-Net uses an encoder–decoder structure. The encoder repeatedly applies convolution blocks and downsampling to extract increasingly abstract features while reducing spatial resolution. The decoder upsamples feature maps to recover spatial detail. At each matching resolution, encoder features are copied across a skip connection and concatenated with decoder features. This gives the decoder access to both high-level context and fine localization detail.

**Flow:** Encoder downsampling path → bottleneck → decoder upsampling path + concatenated encoder skips → 1×1 output convolution → pixel-wise class map.

## U-Net++

U-Net++ redesigns the skip pathways as nested, dense convolutional pathways. Instead of one direct skip from encoder to decoder at each scale, it inserts intermediate convolution nodes that progressively transform encoder features before they meet decoder features. These nested pathways aim to reduce the semantic gap between encoder and decoder representations. Deep supervision may attach output heads at multiple decoder depths, enabling intermediate predictions during training.

**Key distinction:** U-Net has direct skip connections; U-Net++ uses nested, progressively refined skip pathways.

## Attention U-Net

Attention U-Net adds attention gates to skip connections. An attention gate uses a gating signal from a coarser decoder feature and the corresponding encoder feature to calculate spatial attention coefficients. The encoder feature is weighted before being passed to the decoder. This helps the network emphasize relevant regions and suppress irrelevant background responses.

**Key distinction:** The skip connection is filtered by learned attention rather than passed unchanged.

## ResUNet

ResUNet incorporates residual blocks into a U-Net-like encoder–decoder. Within a residual block, convolutional transformations are added to an identity or projection shortcut. This improves information and gradient flow through the convolutional blocks. The U-shaped encoder–decoder still provides multi-scale context and localization, while residual learning changes how features are transformed inside the network.

## FCN

A Fully Convolutional Network replaces the fully connected classification head with convolutional operations so it can produce spatial prediction maps. Intermediate feature maps are upsampled to the input resolution. FCN variants combine coarse deep features with shallower, higher-resolution features through skip fusion (for example, FCN-32s, FCN-16s, and FCN-8s). The deeper map provides semantic context; shallow maps help recover localization.

## DeepLabV3

DeepLabV3 uses atrous (dilated) convolution to enlarge the receptive field without reducing feature-map resolution as aggressively as ordinary strided convolution. Its Atrous Spatial Pyramid Pooling (ASPP) module applies parallel atrous convolutions at different dilation rates, often alongside an image-level pooling branch. The branch outputs are combined to capture context at multiple scales. A prediction head then produces segmentation logits, which are upsampled to the desired resolution.

## Architectural comparison

| Model | Core architecture | How spatial information is handled | Main distinction |
|---|---|---|---|
| U-Net | Encoder–decoder | Direct encoder-to-decoder skip concatenation | Strong general-purpose localization structure |
| U-Net++ | Nested encoder–decoder | Refined, nested skip pathways; optional deep supervision | Reduces semantic gap across skip paths |
| Attention U-Net | U-Net with attention gates | Learns which encoder regions to pass through skips | Focuses skip features on relevant regions |
| ResUNet | Residual U-shaped network | Residual additions inside convolution blocks | Easier feature/gradient flow within blocks |
| FCN | Fully convolutional prediction network | Upsampling and fusion of coarse/deep with shallow features | Converts classification CNNs into dense pixel predictors |
| DeepLabV3 | Atrous CNN + ASPP | Multi-rate dilated context aggregation | Captures multi-scale context without repeated downsampling |

## Output and evaluation

For binary segmentation, the output head commonly produces one logit map; sigmoid converts logits to probabilities. For multi-class segmentation, it commonly produces one channel per class; softmax is applied across channels. Compare models using Dice, IoU, precision/recall, and boundary-sensitive metrics where appropriate. Keep patient or subject separation intact when working with medical images.

**Repository note:** Current subfolders: AttentionUNet, DeepLabV3, FCN, ResUNet, UNet, and UNetPlusPlus. Check each implementation for its exact encoder, skip fusion, normalization, and output activation.
