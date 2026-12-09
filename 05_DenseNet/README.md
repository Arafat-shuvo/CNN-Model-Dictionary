# DenseNet Architectures

DenseNet (Densely Connected Convolutional Network) encourages feature reuse by connecting each layer to every later layer within a dense block. A layer does not receive only the output of the immediately preceding layer; it receives the concatenation of all earlier feature maps in that block.

## Dense connectivity

Let the input to a dense block be x₀. The first layer produces x₁ = H₁(x₀). The next layer receives [x₀, x₁], and produces x₂ = H₂([x₀, x₁]). A later layer receives [x₀, x₁, x₂], and so on. Here, brackets mean channel-wise concatenation, not element-wise addition.

Each layer typically uses BatchNorm, ReLU, and a 3×3 convolution. A bottleneck variant inserts a 1×1 convolution before the 3×3 convolution to reduce the number of input channels and computation. The growth rate controls how many new feature channels each layer contributes. Because earlier features remain available, later layers can reuse low-level and mid-level representations.

## Dense blocks and transition layers

A DenseNet alternates dense blocks with transition layers. A transition layer commonly uses BatchNorm, 1×1 convolution, and average pooling. The 1×1 convolution can compress the channel dimension, while average pooling reduces spatial resolution. This controls the growth of feature maps between dense blocks.

**Flow:** Stem convolution/pooling → Dense Block → Transition → Dense Block → Transition → Dense Block → final normalization / activation → global average pooling → classifier.

## DenseNet121, DenseNet169, and DenseNet201

These common variants share the dense connectivity principle but differ in how many layers are placed across their dense blocks. Increasing the depth provides more opportunities for feature reuse and transformation, while increasing computation, activation storage, and memory demand. The number in the model name is a depth designation, not a claim about accuracy.

## Architectural comparison

| Variant | Connectivity | Main difference | Consequence |
|---|---|---|---|
| DenseNet121 | Every layer receives earlier block features | Shallower configuration | Lower depth and resource demand among these variants |
| DenseNet169 | Same dense-block design | More layers than DenseNet121 | Deeper feature transformations and greater cost |
| DenseNet201 | Same dense-block design | More layers than DenseNet169 | Deepest of these variants and generally highest activation-memory demand |

## DenseNet versus ResNet

ResNet typically combines a transformed feature tensor with the shortcut using element-wise addition. DenseNet concatenates feature maps along the channel axis. Addition keeps channel width fixed when shapes match; concatenation increases channel width as layers are added. Dense connectivity promotes explicit feature reuse, but can require substantial memory because earlier feature maps remain available.

**Repository note:** The current folder contains a family-level `model.py` and no named variant subfolders. DenseNet121/169/201 are standard family variants for reference, not evidence of separate implementations in this repository.
