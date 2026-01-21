# ---------------------------------------------
#  resnet.py  ——  PyTorch 1.12+ 修正版（完整）
# ---------------------------------------------
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List


# ------------- identity_block -------------
def identity_block(in_channels: int,
                   kernel_size: int,
                   filters: List[int],
                   stage: int,
                   block: str,
                   use_bias: bool = True,
                   train_bn: bool = True) -> nn.Module:
    nb_filter1, nb_filter2, nb_filter3 = filters

    layers = []
    # 1x1
    layers.append(nn.Conv2d(in_channels, nb_filter1, 1, bias=use_bias))
    layers.append(nn.BatchNorm2d(nb_filter1, eps=1e-5, momentum=0.9))
    if train_bn:
        layers[-1].train()
    layers.append(nn.ReLU(inplace=True))

    # 3x3
    layers.append(nn.Conv2d(nb_filter1, nb_filter2, kernel_size,
                            padding=kernel_size//2, bias=use_bias))
    layers.append(nn.BatchNorm2d(nb_filter2, eps=1e-5, momentum=0.9))
    if train_bn:
        layers[-1].train()
    layers.append(nn.ReLU(inplace=True))

    # 1x1
    layers.append(nn.Conv2d(nb_filter2, nb_filter3, 1, bias=use_bias))
    layers.append(nn.BatchNorm2d(nb_filter3, eps=1e-5, momentum=0.9))
    if train_bn:
        layers[-1].train()

    main_seq = nn.Sequential(*layers)
    shortcut_seq = nn.Identity()          # 恒等映射

    class _IdentityBlock(nn.Module):
        def __init__(self, main: nn.Sequential, shortcut: nn.Module):
            super().__init__()
            self.main = main
            self.shortcut = shortcut

        def forward(self, x):
            return F.relu(self.main(x) + self.shortcut(x), inplace=True)

    return _IdentityBlock(main_seq, shortcut_seq)


# ------------- conv_block -------------
def conv_block(in_channels: int,
               kernel_size: int,
               filters: List[int],
               stage: int,
               block: str,
               strides: tuple = (2, 2),
               use_bias: bool = True,
               train_bn: bool = True) -> nn.Module:
    nb_filter1, nb_filter2, nb_filter3 = filters

    layers = []
    # 1x1
    layers.append(nn.Conv2d(in_channels, nb_filter1, 1,
                            stride=strides, bias=use_bias))
    layers.append(nn.BatchNorm2d(nb_filter1, eps=1e-5, momentum=0.9))
    if train_bn:
        layers[-1].train()
    layers.append(nn.ReLU(inplace=True))

    # 3x3
    layers.append(nn.Conv2d(nb_filter1, nb_filter2, kernel_size,
                            padding=kernel_size//2, bias=use_bias))
    layers.append(nn.BatchNorm2d(nb_filter2, eps=1e-5, momentum=0.9))
    if train_bn:
        layers[-1].train()
    layers.append(nn.ReLU(inplace=True))

    # 1x1
    layers.append(nn.Conv2d(nb_filter2, nb_filter3, 1, bias=use_bias))
    layers.append(nn.BatchNorm2d(nb_filter3, eps=1e-5, momentum=0.9))
    if train_bn:
        layers[-1].train()

    main_seq = nn.Sequential(*layers)

    # shortcut
    shortcut_seq = nn.Sequential(
        nn.Conv2d(in_channels, nb_filter3, 1, stride=strides, bias=use_bias),
        nn.BatchNorm2d(nb_filter3, eps=1e-5, momentum=0.9)
    )
    if train_bn:
        shortcut_seq[-1].train()

    class _ConvBlock(nn.Module):
        def __init__(self, main: nn.Sequential, shortcut: nn.Sequential):
            super().__init__()
            self.main = main
            self.shortcut = shortcut

        def forward(self, x):
            return F.relu(self.main(x) + self.shortcut(x), inplace=True)

    return _ConvBlock(main_seq, shortcut_seq)


# ------------- ResNet Backbone -------------
def get_resnet(input_channels: int = 3, train_bn: bool = True) -> nn.Module:
    class ResNetBackbone(nn.Module):
        def __init__(self, train_bn: bool):
            super().__init__()
            # stem
            self.pad = nn.ZeroPad2d(3)
            self.conv1 = nn.Conv2d(input_channels, 64, kernel_size=7,
                                   stride=2, padding=0, bias=True)
            self.bn1 = nn.BatchNorm2d(64, eps=1e-5, momentum=0.9)
            self.relu = nn.ReLU(inplace=True)
            self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

            # stages
            self.c2 = self._make_stage(64,  [64, 64, 256], 3, stride=1, train_bn=train_bn)
            self.c3 = self._make_stage(256, [128, 128, 512], 4, stride=2, train_bn=train_bn)
            self.c4 = self._make_stage(512, [256, 256, 1024], 6, stride=2, train_bn=train_bn)
            self.c5 = self._make_stage(1024, [512, 512, 2048], 3, stride=2, train_bn=train_bn)

        def _make_stage(self, in_ch: int, filters: List[int], num_blocks: int,
                        stride: int, train_bn: bool):
            blocks = []
            # 第一个 block 负责下采样 / 改通道
            blocks.append(conv_block(in_ch, 3, filters, 0, 'a',
                                     strides=(stride, stride),
                                     use_bias=True, train_bn=train_bn))
            # 其余 identity
            for i in range(1, num_blocks):
                blocks.append(identity_block(filters[2], 3, filters, 0,
                                             chr(ord('a') + i),
                                             use_bias=True, train_bn=train_bn))
            return nn.Sequential(*blocks)

        def forward(self, x):
            x = self.pad(x)
            x = self.conv1(x)
            x = self.bn1(x)
            x = self.relu(x)
            c1 = x
            x = self.maxpool(x)

            x = self.c2(x)
            c2 = x
            x = self.c3(x)
            c3 = x
            x = self.c4(x)
            c4 = x
            x = self.c5(x)
            c5 = x

            return [c1, c2, c3, c4, c5]   # 与 FPN 对齐

    return ResNetBackbone(train_bn)