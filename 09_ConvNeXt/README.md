# ConvNeXt Architectures

ConvNeXt revisits a conventional convolutional network using design choices popularized by modern vision transformers. It retains convolution as its core operation but updates the stem, stage structure, normalization, activation, and block layout to create a modernized hierarchical CNN.

## ConvNeXt block

A typical ConvNeXt block applies a 7×7 depthwise convolution, then LayerNorm, then a pointwise channel expansion (implemented as a linear layer or 1×1 convolution), GELU activation, and a pointwise projection back to the original channel dimension. A residual shortcut adds the block input to the transformed output. Layer scale and stochastic depth may be used in standard configurations.

The 7×7 depthwise convolution gives each channel a relatively large spatial receptive field without performing full cross-channel mixing. The pointwise expansion and projection perform channel mixing efficiently. LayerNorm is used instead of the BatchNorm pattern common in many earlier CNNs.

**Block flow:** 7×7 Depthwise Conv → LayerNorm → Channel expansion → GELU → Channel projection → Residual addition.

## Hierarchical stages

ConvNeXt uses a multi-stage hierarchy. A stem downsamples the input and creates the initial channel representation. Between stages, downsampling layers reduce spatial resolution and increase channel width. Each stage repeats ConvNeXt blocks at its own resolution. The final representation is globally pooled and passed to the classification head.

## Model sizes

ConvNeXt-Tiny, Small, Base, and Large share the same general block design but use different channel dimensions and block counts. Larger variants provide more capacity and require more computation and memory. The labels refer to model scale, not a different core block.

## Architectural comparison

| Variant | Core block | What changes | Practical implication |
|---|---|---|---|
| ConvNeXt-Tiny | 7×7 depthwise + pointwise MLP-like channel mixing + residual | Smallest configuration in this set | Lower-capacity, lower-cost starting point |
| ConvNeXt-Small | Same block | Wider/deeper configuration than Tiny | Increased representation and compute |
| ConvNeXt-Base | Same block | Larger stage dimensions/configuration | Higher capacity and resource use |
| ConvNeXt-Large | Same block | Largest configuration in this set | Highest capacity and deployment cost |

## ConvNeXt versus a Vision Transformer

A Vision Transformer uses self-attention to mix information across tokens. ConvNeXt uses convolutional operations, including depthwise spatial filtering and pointwise channel mixing. Its block borrows some modern training and design choices, but it is still a CNN and does not become a transformer.

**Repository note:** This folder currently contains a family-level `model.py`, not separate size-specific directories. Check the code for exact stage depths, channel dimensions, normalization, and stochastic-depth settings.
