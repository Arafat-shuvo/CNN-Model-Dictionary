# CNN Architecture Index

This index distinguishes complete model implementations from reusable building blocks and planned entries.

## Available in this initial release

| Architecture | Family | Typical input | Output | Status |
|---|---|---:|---|---|
| LeNet-5-style | Early CNN | 1x32x32 | Class logits | Implemented |
| AlexNet-style | Early CNN | 3x224x224 | Class logits | Implemented |
| VGG-11/13/16/19-style | VGG | 3x224x224 | Class logits | Implemented |
| ResNet BasicBlock | Residual | NCHW feature map | Feature map | Building block |
| ResNet Bottleneck | Residual | NCHW feature map | Feature map | Building block |
| U-Net 2D | Encoder-decoder | NCHW image | NCHW segmentation logits | Implemented |

## Planned classification families
- ZFNet
- GoogLeNet and Inception v1/v2/v3/v4
- ResNet-18/34/50/101/152 and ResNeXt
- DenseNet-121/169/201
- SqueezeNet
- MobileNet V1/V2/V3
- ShuffleNet V1/V2
- EfficientNet B0-B7 and EfficientNetV2
- RegNet, NFNet, ConvNeXt and ConvNeXt V2

## Planned object-detection families
- R-CNN, Fast R-CNN, Faster R-CNN
- SSD, RetinaNet, FCOS
- YOLO family and EfficientDet

## Planned segmentation families
- FCN, SegNet, PSPNet, FPN, LinkNet
- U-Net++, Attention U-Net, ResUNet, ResUNet++
- DeepLabV3 and DeepLabV3+
- 3D U-Net, V-Net, nnU-Net, UNet 3+

## Medical image analysis focus
The medical-imaging section will prioritize 2D/3D segmentation, multi-modal inputs, class imbalance, patient-level data splitting, Dice/IoU metrics, and reproducibility. Architectures are not clinical devices and require independent validation.

## Suggested learning order
1. Understand convolution, padding, stride, pooling, receptive field, and feature maps.
2. Implement LeNet-5 and AlexNet.
3. Study VGG's depth and repeated convolution blocks.
4. Learn residual connections through ResNet blocks.
5. Compare dense connections, depthwise separable convolution, and compound scaling.
6. Study encoder-decoder skip connections through U-Net.
7. Move to attention-based, 3D, detection, and hybrid CNN-transformer models.
