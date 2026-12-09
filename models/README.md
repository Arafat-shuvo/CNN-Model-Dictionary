# Model Implementations

- `classification.py`: LeNet-5, AlexNet, VGG-11/13/16/19-style models, and ResNet residual building blocks.
- `unet.py`: a four-level 2D U-Net.

All classifiers return logits, not probabilities. Use `torch.nn.CrossEntropyLoss` directly with classifier logits. U-Net returns segmentation logits; use a loss suitable for the target encoding (for example, CrossEntropyLoss for integer class masks).

These are educational implementations. They do not include pretrained weights.
