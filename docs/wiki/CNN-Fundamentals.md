# CNN Fundamentals

A Convolutional Neural Network learns visual patterns directly from image-like data. Instead of connecting every input pixel to every neuron immediately, a CNN applies small learnable filters across local regions. This allows it to detect patterns such as edges, textures, shapes and object parts.

## Image and feature tensors

A common PyTorch image tensor has shape:

`(B, C, H, W)`

- **B:** batch size — number of images processed together.
- **C:** channels — for example, 1 for grayscale or 3 for RGB.
- **H:** height.
- **W:** width.

A 3D medical image batch commonly uses `(B, C, D, H, W)`, where D is depth.

## Convolution

A convolutional layer applies learnable kernels (filters) to local input regions. Each filter produces a feature map. Early filters often respond to simple patterns; deeper layers combine these responses into more complex representations.

For a 2D convolution, the output size along one axis is:

`Output = floor((Input + 2 × Padding − Dilation × (Kernel − 1) − 1) / Stride + 1)`

This formula helps determine feature-map dimensions before implementing a network.

## Kernel size

The kernel is the spatial size of a filter.

- A 3×3 kernel focuses on a relatively local neighbourhood.
- A 5×5 kernel covers a wider region in one operation.
- Stacking multiple small kernels can build a larger effective receptive field while introducing additional nonlinearities.

Kernel choice affects compute, spatial detail and the receptive field.

## Stride and padding

**Stride** is the number of pixels the filter moves at each step. A stride greater than one reduces spatial resolution.

**Padding** adds values around the input boundary. It can preserve spatial dimensions or control the output size. Common choices include valid padding (no added border) and same-style padding (chosen to preserve dimensions for stride one).

## Pooling and downsampling

Pooling reduces the spatial size of feature maps.

- **Max pooling** keeps the largest value in each local region.
- **Average pooling** computes the average value.
- **Strided convolution** learns the downsampling operation.

Downsampling reduces computation and increases the effective receptive field, but it can discard fine spatial detail.

## Activation functions

A convolution alone is a linear operation. Activation functions introduce nonlinearity.

- **ReLU:** `f(x) = max(0, x)`; widely used and computationally simple.
- **GELU:** smooth activation used in many modern architectures.
- **Sigmoid:** maps values to (0, 1), often used for binary/multi-label output probabilities.
- **Softmax:** converts class logits into a probability distribution across mutually exclusive classes.

## Receptive field

The receptive field is the region of the original input that can influence a feature at a particular layer. It generally grows as layers are stacked and as downsampling is applied. Larger receptive fields help capture broader context, while high-resolution feature maps preserve localization detail.

## Normalization

Batch Normalization normalizes activations using batch statistics during training and running statistics during inference. Other choices include Group Normalization and Instance Normalization. Normalization selection can depend on batch size, task and architecture.

## Skip connections

A skip connection transfers information from an earlier stage to a later stage.

- **Residual addition:** adds a transformed feature to its shortcut.
- **Concatenation:** joins feature channels, often used in U-Net-style networks.
- **Attention-gated skip:** filters encoder information before it reaches the decoder.

Skip connections can improve gradient flow or preserve spatial details, depending on their design.

## Loss functions

Choose the loss based on the task and target encoding.

| Task | Common losses |
|---|---|
| Single-label classification | Cross-entropy |
| Multi-label classification | Binary cross-entropy |
| Binary segmentation | BCE, Dice, BCE + Dice |
| Multi-class segmentation | Cross-entropy, Dice, Dice + CE |
| Object detection | Classification + box regression objectives |

A loss value alone is not an evaluation metric. Always report task-appropriate metrics on held-out data.

## Further reading

Continue with [Architecture Families](Architecture-Families.md) or the [Glossary](Glossary.md).
