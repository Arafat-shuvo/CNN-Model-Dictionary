# V-Net — Complete Volumetric Segmentation Architecture

V-Net is a fully convolutional 3D encoder–decoder for volumetric medical-image segmentation. It uses residual learning within its convolutional stages and was designed to segment 3D structures while addressing foreground/background imbalance.

## Architecture diagram

```mermaid
flowchart TD
 I["Input 3D volume"] --> IN["Initial 3D convolution block"]
 IN --> D1["Downsampling residual stage"]
 D1 --> D2["Deeper residual stage"]
 D2 --> D3["Deeper residual stage"]
 D3 --> BOT["Deepest 3D residual stage"]
 BOT --> U3["Transposed 3D convolution / upsample"]
 D3 --> SK3["Combine encoder and decoder features"]
 U3 --> SK3
 SK3 --> U2["Residual decoder stage"]
 D2 --> SK2["Combine skip features"]
 U2 --> SK2
 SK2 --> U1["Residual decoder stage"]
 D1 --> SK1["Combine skip features"]
 U1 --> SK1
 SK1 --> U0["Final decoder stage"]
 U0 --> OUT["1×1×1 Conv → voxel-wise segmentation"]
```

## Residual convolution stage

A V-Net stage applies multiple 3D convolutions to extract volumetric features. The transformed features are combined with a shortcut from the stage input. If the channel count changes, a projection aligns the shortcut dimensions. The residual addition helps information and gradients pass through deeper 3D stacks.

## Encoder path

The encoder begins with 3D convolutions at the input resolution. Downsampling stages reduce depth, height, and width while increasing the number of feature channels. This creates progressively larger receptive fields and encodes broader anatomical context. V-Net variants may use strided convolutions for downsampling rather than relying only on pooling.

## Decoder path and skip fusion

The decoder uses transposed 3D convolutions or upsampling to restore spatial resolution. At corresponding scales, encoder information is combined with decoder features. The original V-Net design uses feature combination across the contracting and expanding paths; exact concatenation/addition choices depend on implementation. Decoder convolutions refine the fused features into a dense volumetric representation.

## Output and Dice objective

A final 1×1×1 convolution maps the last feature tensor to voxel-wise class scores. The original V-Net introduced a Dice-based objective to address severe foreground/background imbalance common in medical segmentation. Dice directly measures overlap between predicted and reference foreground regions, rather than allowing the large background class to dominate a simple pixel-wise objective.

## V-Net versus 3D U-Net

Both use a 3D encoder–decoder and multi-scale feature fusion. V-Net emphasizes residual convolutional stages and a volumetric design with a Dice-based training objective. 3D U-Net is the more general U-shaped 3D formulation and can use a range of convolution blocks and losses.

## Implementation note

V-Net has several reimplementations. Residual stage depths, downsampling operators, feature fusion, normalization, and loss are not universal. Inspect `model.py` and the training code for the exact implementation.
