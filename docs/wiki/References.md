# References and Further Reading

The references below are foundational papers or official project resources associated with the architecture families discussed in this repository. Check the original paper and the exact implementation/version before reproducing an architecture.

## Foundational CNNs

- LeCun et al., *Gradient-Based Learning Applied to Document Recognition* (1998). [Paper](http://yann.lecun.com/exdb/publis/pdf/lecun-98.pdf)
- Krizhevsky, Sutskever and Hinton, *ImageNet Classification with Deep Convolutional Neural Networks* (2012). [NeurIPS paper](https://papers.nips.cc/paper/2012/hash/c399862d3b9d6b76c8436e924a68c45b-Abstract.html)
- Zeiler and Fergus, *Visualizing and Understanding Convolutional Networks* (2014). [arXiv](https://arxiv.org/abs/1311.2901)

## Classification backbones

- Simonyan and Zisserman, *Very Deep Convolutional Networks for Large-Scale Image Recognition* (2014). [arXiv](https://arxiv.org/abs/1409.1556)
- Szegedy et al., *Going Deeper with Convolutions* (2014). [arXiv](https://arxiv.org/abs/1409.4842)
- He et al., *Deep Residual Learning for Image Recognition* (2015). [arXiv](https://arxiv.org/abs/1512.03385)
- Huang et al., *Densely Connected Convolutional Networks* (2016). [arXiv](https://arxiv.org/abs/1608.06993)
- Xie et al., *Aggregated Residual Transformations for Deep Neural Networks* (ResNeXt, 2016). [arXiv](https://arxiv.org/abs/1611.05431)
- Howard et al., *MobileNets: Efficient Convolutional Neural Networks for Mobile Vision Applications* (2017). [arXiv](https://arxiv.org/abs/1704.04861)
- Tan and Le, *EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks* (2019). [arXiv](https://arxiv.org/abs/1905.11946)
- Liu et al., *A ConvNet for the 2020s* (ConvNeXt, 2022). [CVF paper](https://openaccess.thecvf.com/content/CVPR2022/html/Liu_A_ConvNet_for_the_2020s_CVPR_2022_paper.html)

## Segmentation and detection

- Long, Shelhamer and Darrell, *Fully Convolutional Networks for Semantic Segmentation* (2015). [arXiv](https://arxiv.org/abs/1411.4038)
- Ronneberger, Fischer and Brox, *U-Net: Convolutional Networks for Biomedical Image Segmentation* (2015). [arXiv](https://arxiv.org/abs/1505.04597)
- He et al., *Mask R-CNN* (2017) — useful extension of region-based detection to instance segmentation. [arXiv](https://arxiv.org/abs/1703.06870)
- Redmon et al., *You Only Look Once: Unified, Real-Time Object Detection* (2016). [arXiv](https://arxiv.org/abs/1506.02640)
- Liu et al., *SSD: Single Shot MultiBox Detector* (2016). [arXiv](https://arxiv.org/abs/1512.02325)
- Ren et al., *Faster R-CNN: Towards Real-Time Object Detection with Region Proposal Networks* (2015). [arXiv](https://arxiv.org/abs/1506.01497)
- Chen et al., *Encoder-Decoder with Atrous Separable Convolution for Semantic Image Segmentation* (DeepLabV3+). [arXiv](https://arxiv.org/abs/1802.02611)

## Medical image analysis

- Çiçek et al., *3D U-Net: Learning Dense Volumetric Segmentation from Sparse Annotation* (2016). [arXiv](https://arxiv.org/abs/1606.06650)
- Milletari et al., *V-Net: Fully Convolutional Neural Networks for Volumetric Medical Image Segmentation* (2016). [arXiv](https://arxiv.org/abs/1606.04797)
- Isensee et al., *nnU-Net: a self-configuring method for deep learning-based biomedical image segmentation* (2021). [Nature Methods](https://www.nature.com/articles/s41592-020-01008-z)
- Li et al., *H-DenseUNet: Hybrid Densely Connected UNet for Liver and Tumor Segmentation from CT Volumes* (2018). [arXiv](https://arxiv.org/abs/1709.07330)

## Framework documentation

- [PyTorch documentation](https://pytorch.org/docs/stable/index.html)
- [Torchvision models](https://pytorch.org/vision/stable/models.html)
- [MONAI documentation](https://docs.monai.io/)
- [nnU-Net project](https://github.com/MIC-DKFZ/nnUNet)

## Citation note

Use the original paper for architectural claims and cite the exact codebase/checkpoint for implementation-specific claims. A model name alone may refer to multiple variants.
