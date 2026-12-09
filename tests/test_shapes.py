import torch

from models.classification import AlexNet, LeNet5, VGG, BasicBlock, Bottleneck
from models.unet import UNet


def test_lenet_output_shape():
    assert LeNet5(num_classes=10)(torch.randn(2, 1, 32, 32)).shape == (2, 10)


def test_alexnet_output_shape():
    assert AlexNet(num_classes=7)(torch.randn(1, 3, 224, 224)).shape == (1, 7)


def test_vgg_output_shape():
    model = VGG("VGG11", num_classes=5)
    assert model(torch.randn(1, 3, 224, 224)).shape == (1, 5)


def test_residual_blocks_output_shape():
    basic = BasicBlock(16, 16)
    assert basic(torch.randn(2, 16, 32, 32)).shape == (2, 16, 32, 32)
    downsample = torch.nn.Sequential(
        torch.nn.Conv2d(16, 64, 1, bias=False),
        torch.nn.BatchNorm2d(64),
    )
    bottleneck = Bottleneck(16, 16, downsample=downsample)
    assert bottleneck(torch.randn(2, 16, 32, 32)).shape == (2, 64, 32, 32)


def test_unet_output_shape():
    model = UNet(in_channels=4, out_channels=3, base_channels=16)
    assert model(torch.randn(2, 4, 128, 128)).shape == (2, 3, 128, 128)


def test_unet_odd_dimensions():
    model = UNet(in_channels=1, out_channels=2, base_channels=8)
    assert model(torch.randn(1, 1, 129, 131)).shape == (1, 2, 129, 131)
