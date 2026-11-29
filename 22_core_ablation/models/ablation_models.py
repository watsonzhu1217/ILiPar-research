"""Isolated C2 single-branch module; historical model files stay untouched."""

import copy

import torch
from torch import nn


class SingleBranchCBR(nn.Module):
    """The treatment CBR's exact 3x3 Conv-BN branch followed by ReLU6."""

    def __init__(self, treatment_block):
        super().__init__()
        if not hasattr(treatment_block, "rbr_dense") or not hasattr(treatment_block, "rbr_1x1"):
            raise ValueError("Expected an unfused historical two-branch CBR")
        if treatment_block.rbr_identity is not None:
            raise ValueError("The six reviewed C2 positions must not use identity BN")
        self.rbr_dense = copy.deepcopy(treatment_block.rbr_dense)
        self.nonlinearity = copy.deepcopy(treatment_block.nonlinearity)
        self.deploy = False

    def forward(self, x):
        if hasattr(self, "rbr_reparam"):
            return self.nonlinearity(self.rbr_reparam(x))
        return self.nonlinearity(self.rbr_dense.bn(self.rbr_dense.conv(x)))

    def switch_to_deploy(self):
        if hasattr(self, "rbr_reparam"):
            return
        conv = self.rbr_dense.conv
        bn = self.rbr_dense.bn
        if self.training or bn.training:
            raise RuntimeError("Eval mode and frozen BN running statistics required for folding")
        scale = bn.weight / torch.sqrt(bn.running_var + bn.eps)
        weight = conv.weight * scale.reshape(-1, 1, 1, 1)
        bias = bn.bias - bn.running_mean * scale
        fused = nn.Conv2d(conv.in_channels, conv.out_channels, conv.kernel_size,
                          stride=conv.stride, padding=conv.padding, dilation=conv.dilation,
                          groups=conv.groups, bias=True, padding_mode=conv.padding_mode)
        fused = fused.to(device=weight.device, dtype=weight.dtype)
        with torch.no_grad():
            fused.weight.copy_(weight)
            fused.bias.copy_(bias)
        self.rbr_reparam = fused
        del self.rbr_dense
        self.deploy = True
