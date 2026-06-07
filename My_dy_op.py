'''
动态组件定义
包含可动态选择通道的 Conv / BatchNorm / Linear / Pool / LayerNorm 等组件
通道选择通过 channel_choice 属性控制，支持整数索引和 one-hot 向量两种模式
'''
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

__all__ = [
    'DSConv1d', 'DSConv2d', 'DSdwConv1d', 'DSpwConv1d', 'DSdwConv2d', 'DSpwConv2d',
    'DSConvTranspose1d', 'DSConvTranspose2d',
    'DSBatchNorm1d', 'DSBatchNorm2d', 'DSLinear',
    'DSAvgPool2d', 'DSAvgPool1d', 'DSMaxPool1d', 'DSMaxPool2d',
    'DSAdaptiveAvgPool2d', 'DSAdaptiveAvgPool1d',
    'DSMaxUnpool1d', 'DSMaxUnpool2d',
    'DSNonDynamicallyQuantizableLinear', 'DSLayerNorm'
]

def apply_differentiable_gate_channel(x, channel_gate, channel_list, layer_type='conv'):
    """根据 channel_gate（one-hot 权重）对输出通道做可微裁剪，未选中的通道置零"""
    ret = torch.zeros_like(x)
    if not isinstance(channel_gate, torch.Tensor):
        ret[:, :channel_list[channel_gate]] += x[:, :channel_list[channel_gate]]
    else:
        for idx in range(len(channel_list)):
            if channel_list[idx] != 0:
                if channel_gate.shape[0] == x.shape[0]:
                    b = channel_gate[:, idx]
                elif channel_gate.shape[0] == x.shape[1]:
                    b = channel_gate[None, :, idx]
                else:
                    continue
                if layer_type == 'linear':
                    for _ in range(len(x.shape) - 2):
                        b = b.unsqueeze(-1)
                    ret[..., :channel_list[idx]] += x[..., :channel_list[idx]] * b.expand_as(x[..., :channel_list[idx]])
                else:
                    for _ in range(len(x.shape) - 2):
                        b = b.unsqueeze(-1)
                    ret[:, :channel_list[idx]] += x[:, :channel_list[idx]] * b.expand_as(x[:, :channel_list[idx]])
    return ret


class DSConv2d(nn.Conv2d):
    """动态 2D 卷积，支持通过 channel_choice 选择不同的输入/输出通道数"""
    def __init__(self,
                 in_channels_list,
                 out_channels_list,
                 kernel_size,
                 stride=1,
                 dilation=1,
                 groups=1,
                 bias=True,
                 padding=[0, 0],
                 padding_mode='zeros'):
        if not isinstance(in_channels_list, (list, tuple)):
            in_channels_list = [in_channels_list]
        if not isinstance(out_channels_list, (list, tuple)):
            out_channels_list = [out_channels_list]
        super(DSConv2d, self).__init__(
            in_channels=in_channels_list[-1],
            out_channels=out_channels_list[-1],
            kernel_size=kernel_size,
            stride=stride,
            dilation=dilation,
            groups=groups,
            bias=bias,
            padding=padding,
            padding_mode=padding_mode)
        if padding is not None:
            padding = ((self.stride[0] - 1) + self.dilation[0] * (
                    self.kernel_size[0] - 1)) // 2
            self.padding = (padding, padding)
        else:
            self.padding = padding
        self.in_channels_list = in_channels_list
        self.out_channels_list = out_channels_list
        self.channel_choice = -1
        self.in_chn_static = len(in_channels_list) == 1
        self.out_chn_static = len(out_channels_list) == 1
        self.running_inc = self.in_channels
        self.running_outc = self.out_channels
        self.running_kernel_size = self.kernel_size
        self.running_groups = self.groups
        self.my_mode = 'largest'
        self.in_channels_list_tensor = torch.from_numpy(
            np.array(self.in_channels_list)).float().cuda()
        self.out_channels_list_tensor = torch.from_numpy(
            np.array(self.out_channels_list)).float().cuda()

    def forward(self, x):
        if self.my_mode == 'dynamic' and isinstance(self.channel_choice, tuple):
            weight = self.weight
            if not self.in_chn_static:
                if isinstance(self.channel_choice, int):
                    self.running_inc = self.in_channels_list[self.channel_choice]
                    weight = self.weight[:, :self.running_inc // self.groups]
                else:
                    self.running_inc = torch.matmul(self.channel_choice[0], self.in_channels_list_tensor)

            if not self.out_chn_static:
                self.running_outc = torch.matmul(self.channel_choice[0], self.out_channels_list_tensor)

            output = F.conv2d(x, weight, self.bias, self.stride,
                              self.padding, self.dilation, self.groups)
            if not self.out_chn_static:
                output = apply_differentiable_gate_channel(
                    output, self.channel_choice[0], self.out_channels_list)
            self.channel_choice = -1
            return output
        else:
            if not self.in_chn_static:
                self.running_inc = x.size(1)
            if not self.out_chn_static:
                self.running_outc = self.out_channels_list[self.channel_choice]
            else:
                self.running_outc = self.out_channels_list[-1]
            weight = self.weight[:self.running_outc, :self.running_inc // self.groups]
            bias = self.bias[:self.running_outc] if self.bias is not None else None
            self.channel_choice = -1
            return F.conv2d(input=x, weight=weight, bias=bias,
                            stride=self.stride, padding=self.padding,
                            dilation=self.dilation, groups=self.running_groups)

# if __name__ == '__main__':
#     from My_Prun_Tool.My_model_profiling import *
#     # a = DSConv2d([24,33],[48,66],groups=3,kernel_size=11).cuda()
#     # a.channel_choice = 0
#     # # a.channel_choice = (torch.Tensor([[1,0]]).cuda(),torch.Tensor([[0]]).cuda())
#     # # a.my_mode = 'dynamic'
#     # d = torch.rand(68,33,12,12).cuda()
#     # print('wa',a.weight.shape,'sdas')
#     # print(a(d).shape)
#     # a = DSConv2d(6, 15, groups=3, kernel_size=11).cuda()
#     a = DSConv2d(2,[2,3], kernel_size=1).cuda()
#     # a = DSConv2d(18, [6, 66], groups=3, kernel_size=11).cuda()
#     a.channel_choice = 0
#
#
#     d = torch.rand(1, 2, 2, 1).cuda()
#     out1 = a(d)
#     print(out1)
#     print(out1.shape)
#     a.channel_choice = (torch.Tensor([[1,0]]).cuda(),torch.Tensor([[0]]).cuda())
#     a.my_mode = 'dynamic'
#     out2 = a(d)
#     print(out2)
#     print(out2.shape)
#     # resu = My_model_profiling(a, d, use_cuda=False)
#     # print(resu)



class DSConv1d(nn.Conv1d):
    """动态 1D 卷积，支持通过 channel_choice 选择不同的输入/输出通道数"""
    def __init__(self,
                 in_channels_list,
                 out_channels_list,
                 kernel_size,
                 stride=1,
                 dilation=1,
                 groups=1,
                 bias=True,
                 padding=[0],
                 padding_mode='zeros'):
        if not isinstance(in_channels_list, (list, tuple)):
            in_channels_list = [in_channels_list]
        if not isinstance(out_channels_list, (list, tuple)):
            out_channels_list = [out_channels_list]
        super(DSConv1d, self).__init__(
            in_channels=in_channels_list[-1],
            out_channels=out_channels_list[-1],
            kernel_size=kernel_size,
            stride=stride,
            dilation=dilation,
            groups=groups,
            bias=bias,
            padding=padding,
            padding_mode=padding_mode)
        if padding is None:
            padding = ((self.stride[0] - 1) + self.dilation[0] * (
                    self.kernel_size[0] - 1)) // 2
            self.padding = (padding, padding)
        else:
            self.padding = padding
        self.in_channels_list = in_channels_list
        self.out_channels_list = out_channels_list
        self.channel_choice = -1
        self.in_chn_static = len(in_channels_list) == 1
        self.out_chn_static = len(out_channels_list) == 1
        self.running_inc = self.in_channels
        self.running_outc = self.out_channels
        self.running_kernel_size = self.kernel_size
        self.running_groups = self.groups
        self.my_mode = 'largest'
        self.in_channels_list_tensor = torch.from_numpy(
            np.array(self.in_channels_list)).float().cuda()
        self.out_channels_list_tensor = torch.from_numpy(
            np.array(self.out_channels_list)).float().cuda()

    def forward(self, x):
        if self.my_mode == 'dynamic' and isinstance(self.channel_choice, tuple):
            weight = self.weight
            if not self.in_chn_static:
                if isinstance(self.channel_choice, int):
                    self.running_inc = self.in_channels_list[self.channel_choice]
                    weight = self.weight[:, :self.running_inc // self.groups]
                else:
                    self.running_inc = torch.matmul(self.channel_choice[0], self.in_channels_list_tensor)

            if not self.out_chn_static:
                self.running_outc = torch.matmul(self.channel_choice[0], self.out_channels_list_tensor)

            output = F.conv1d(x, weight, self.bias, self.stride,
                              self.padding, self.dilation, self.groups)
            if not self.out_chn_static:
                output = apply_differentiable_gate_channel(
                    output, self.channel_choice[0], self.out_channels_list)
            self.channel_choice = -1
            return output
        else:
            if not self.in_chn_static:
                self.running_inc = x.size(1)
            if not self.out_chn_static:
                self.running_outc = self.out_channels_list[self.channel_choice]
            else:
                self.running_outc = self.out_channels_list[-1]
            weight = self.weight[:self.running_outc, :self.running_inc // self.groups]
            bias = self.bias[:self.running_outc] if self.bias is not None else None
            self.channel_choice = -1
            return F.conv1d(x, weight, bias, self.stride,
                            self.padding, self.dilation, self.running_groups)

if __name__ == '__main__':
    a = DSConv1d(2, [2, 3], kernel_size=1).cuda()
    a.channel_choice = 0
    d = torch.rand(4, 2, 2).cuda()
    out1 = a(d)
    print(out1.shape)

class DSpwConv2d(DSConv2d):
    """动态 Point-wise 2D 卷积 (kernel_size=1)，即 1x1 卷积"""
    def __init__(self,
                 in_channels_list,
                 out_channels_list,
                 bias=True):
        super(DSpwConv2d, self).__init__(
            in_channels_list=in_channels_list,
            out_channels_list=out_channels_list,
            kernel_size=1,
            stride=1,
            dilation=1,
            groups=1,
            bias=bias,
            padding=[0, 0],
            padding_mode='zeros')


class DSdwConv2d(DSConv2d):
    """动态 Depth-wise 2D 卷积 (groups=channels)"""
    def __init__(self,
                 channels_list,
                 kernel_size,
                 stride=1,
                 dilation=1,
                 bias=True):
        super(DSdwConv2d, self).__init__(
            in_channels_list=channels_list,
            out_channels_list=channels_list,
            kernel_size=kernel_size,
            stride=stride,
            dilation=dilation,
            groups=channels_list[-1],
            bias=bias,
            padding=[0,0],
            padding_mode='zeros')

class DSpwConv1d(DSConv1d):
    """动态 Point-wise 1D 卷积 (kernel_size=1)"""
    def __init__(self,
                 in_channels_list,
                 out_channels_list,
                 bias=True):
        super(DSpwConv1d, self).__init__(
            in_channels_list=in_channels_list,
            out_channels_list=out_channels_list,
            kernel_size=1,
            stride=1,
            dilation=1,
            groups=1,
            bias=bias,
            padding=[0],
            padding_mode='zeros')

class DSdwConv1d(DSConv1d):
    """动态 Depth-wise 1D 卷积 (groups=channels)"""
    def __init__(self,
                 channels_list,
                 kernel_size,
                 stride=1,
                 dilation=1,
                 bias=True):
        super(DSdwConv1d, self).__init__(
            in_channels_list=channels_list,
            out_channels_list=channels_list,
            kernel_size=kernel_size,
            stride=stride,
            dilation=dilation,
            groups=channels_list[-1],
            bias=bias,
            padding=[0],
            padding_mode='zeros')


class DSConvTranspose2d(nn.ConvTranspose2d):
    """动态 2D 反卷积，支持通过 channel_choice 选择不同的输入/输出通道数"""
    def __init__(self,
                 in_channels_list,
                 out_channels_list,
                 kernel_size,
                 stride=1,
                 dilation=1,
                 groups=1,
                 bias=True,
                 padding=0,
                 output_padding=[0, 0],
                 padding_mode='zeros'):
        if not isinstance(in_channels_list, (list, tuple)):
            in_channels_list = [in_channels_list]
        if not isinstance(out_channels_list, (list, tuple)):
            out_channels_list = [out_channels_list]
        super(DSConvTranspose2d, self).__init__(
            in_channels=in_channels_list[-1],
            out_channels=out_channels_list[-1],
            kernel_size=kernel_size,
            stride=stride,
            dilation=dilation,
            groups=groups,
            bias=bias,
            padding=padding,
            output_padding=output_padding,
            padding_mode=padding_mode)
        self.padding = padding
        self.output_padding = output_padding
        self.in_channels_list = in_channels_list
        self.out_channels_list = out_channels_list
        self.channel_choice = -1
        self.in_chn_static = len(in_channels_list) == 1
        self.out_chn_static = len(out_channels_list) == 1
        self.running_inc = self.in_channels
        self.running_outc = self.out_channels
        self.running_kernel_size = self.kernel_size
        self.running_groups = self.groups
        self.my_mode = 'largest'
        self.in_channels_list_tensor = torch.from_numpy(
            np.array(self.in_channels_list)).float().cuda()
        self.out_channels_list_tensor = torch.from_numpy(
            np.array(self.out_channels_list)).float().cuda()

    def forward(self, x):
        if self.my_mode == 'dynamic' and isinstance(self.channel_choice, tuple):
            weight = self.weight
            if not self.in_chn_static:
                if isinstance(self.channel_choice, int):
                    self.running_inc = self.in_channels_list[self.channel_choice]
                    weight = self.weight[:, :self.running_inc]
                else:
                    self.running_inc = torch.matmul(self.channel_choice[0], self.in_channels_list_tensor)

            if not self.out_chn_static:
                self.running_outc = torch.matmul(self.channel_choice[0], self.out_channels_list_tensor)

            output = F.conv_transpose2d(x, weight, self.bias, self.stride,
                                        self.padding, self.output_padding, self.groups, self.dilation)
            if not self.out_chn_static:
                output = apply_differentiable_gate_channel(
                    output, self.channel_choice[0], self.out_channels_list)
            self.channel_choice = -1
            return output
        else:
            if not self.in_chn_static:
                self.running_inc = x.size(1)
            if not self.out_chn_static:
                self.running_outc = self.out_channels_list[self.channel_choice]
            else:
                self.running_outc = self.out_channels_list[-1]
            weight = self.weight[:self.running_outc, :self.running_inc]
            bias = self.bias[:self.running_outc] if self.bias is not None else None
            self.channel_choice = -1
            return F.conv_transpose2d(x, weight, bias, self.stride,
                                      self.padding, self.output_padding, self.groups, self.dilation)

# 1d反卷积
class DSConvTranspose1d(nn.ConvTranspose1d):
    """动态 1D 反卷积，支持通过 channel_choice 选择不同的输入/输出通道数"""
    def __init__(self,
                 in_channels_list,
                 out_channels_list,
                 kernel_size,
                 stride=1,
                 dilation=1,
                 groups=1,
                 bias=True,
                 padding=0,
                 output_padding=[0, 0],
                 padding_mode='zeros'):
        if not isinstance(in_channels_list, (list, tuple)):
            in_channels_list = [in_channels_list]
        if not isinstance(out_channels_list, (list, tuple)):
            out_channels_list = [out_channels_list]
        super(DSConvTranspose1d, self).__init__(
            in_channels=in_channels_list[-1],
            out_channels=out_channels_list[-1],
            kernel_size=kernel_size,
            stride=stride,
            dilation=dilation,
            groups=groups,
            bias=bias,
            padding=padding,
            output_padding=output_padding,
            padding_mode=padding_mode)
        if padding is None:
            padding = ((self.stride[0] - 1) + self.dilation[0] * (
                self.kernel_size[0] - 1)) // 2
            self.padding = (padding, padding)
        else:
            self.padding = padding
        self.output_padding = output_padding
        self.in_channels_list = in_channels_list
        self.out_channels_list = out_channels_list
        self.channel_choice = -1
        self.in_chn_static = len(in_channels_list) == 1
        self.out_chn_static = len(out_channels_list) == 1
        self.running_inc = self.in_channels
        self.running_outc = self.out_channels
        self.running_kernel_size = self.kernel_size
        self.running_groups = self.groups
        self.my_mode = 'largest'
        self.in_channels_list_tensor = torch.from_numpy(
            np.array(self.in_channels_list)).float().cuda()
        self.out_channels_list_tensor = torch.from_numpy(
            np.array(self.out_channels_list)).float().cuda()

    def forward(self, x):
        if self.my_mode == 'dynamic' and isinstance(self.channel_choice, tuple):
            weight = self.weight
            if not self.in_chn_static:
                if isinstance(self.channel_choice, int):
                    self.running_inc = self.in_channels_list[self.channel_choice]
                    weight = self.weight[:, :self.running_inc]
                else:
                    self.running_inc = torch.matmul(self.channel_choice[0], self.in_channels_list_tensor)

            if not self.out_chn_static:
                self.running_outc = torch.matmul(self.channel_choice[0], self.out_channels_list_tensor)

            output = F.conv_transpose1d(x, weight, self.bias, self.stride,
                                        self.padding, self.output_padding, self.groups, self.dilation)
            if not self.out_chn_static:
                output = apply_differentiable_gate_channel(
                    output, self.channel_choice[0], self.out_channels_list)
            self.channel_choice = -1
            return output
        else:
            if not self.in_chn_static:
                self.running_inc = x.size(1)
            if not self.out_chn_static:
                self.running_outc = self.out_channels_list[self.channel_choice]
            else:
                self.running_outc = self.out_channels_list[-1]
            weight = self.weight[:self.running_outc, :self.running_inc]
            bias = self.bias[:self.running_outc] if self.bias is not None else None
            self.channel_choice = -1
            return F.conv_transpose1d(x, weight, bias, self.stride,
                                      self.padding, self.output_padding, self.groups, self.dilation)


class DSBatchNorm2d(nn.Module):
    """动态 2D BatchNorm，用 ModuleList 为每个通道档位维护独立的 BN 层"""
    def __init__(self,
                 num_features_list,
                 eps=1e-5,
                 momentum=0.1,
                 affine=True,
                 track_running_stats=True):
        super(DSBatchNorm2d, self).__init__()
        self.out_channels_list = num_features_list
        self.aux_bn = nn.ModuleList([
            nn.BatchNorm2d(channel, affine=False) for channel in
            self.out_channels_list[:-1]])
        self.aux_bn.append(nn.BatchNorm2d(self.out_channels_list[-1],
                                          eps=eps,
                                          momentum=momentum,
                                          affine=affine))
        self.affine = affine
        self.channel_choice = -1
        self.my_mode = 'largest'

    def set_zero_weight(self):
        """将最大档位的 BN weight 置零，用于初始化残差模块"""
        if self.affine:
            nn.init.zeros_(self.aux_bn[-1].weight)

    def forward(self, x):
        self.running_inc = x.size(1)

        if self.my_mode == 'dynamic' and isinstance(self.channel_choice, tuple):
            self.channel_choice, idx = self.channel_choice
            running_mean = torch.zeros_like(self.aux_bn[-1].running_mean).repeat(len(self.out_channels_list), 1)
            running_var = torch.zeros_like(self.aux_bn[-1].running_var).repeat(len(self.out_channels_list), 1)
            for i in range(len(self.out_channels_list)):
                running_mean[i, :self.out_channels_list[i]] += self.aux_bn[i].running_mean
                running_var[i, :self.out_channels_list[i]] += self.aux_bn[i].running_var
            running_mean = torch.matmul(self.channel_choice, running_mean)[..., None, None].expand_as(x)
            running_var = torch.matmul(self.channel_choice, running_var)[..., None, None].expand_as(x)
            weight = self.aux_bn[-1].weight[:self.running_inc] if self.affine else None
            bias = self.aux_bn[-1].bias[:self.running_inc] if self.affine else None

            x = (x - running_mean) / torch.sqrt(running_var + self.aux_bn[-1].eps)
            x = x * weight[..., None, None].expand_as(x) + bias[..., None, None].expand_as(x)
            return apply_differentiable_gate_channel(x, self.channel_choice, self.out_channels_list)

        else:
            idx = self.out_channels_list.index(self.running_inc)
            running_mean = self.aux_bn[idx].running_mean
            running_var = self.aux_bn[idx].running_var
            weight = self.aux_bn[-1].weight[:self.running_inc] if self.affine else None
            bias = self.aux_bn[-1].bias[:self.running_inc] if self.affine else None
            return F.batch_norm(x, running_mean, running_var, weight, bias,
                                self.training, self.aux_bn[-1].momentum, self.aux_bn[-1].eps)

class DSBatchNorm1d(nn.Module):
    """动态 1D BatchNorm，用 ModuleList 为每个通道档位维护独立的 BN 层"""
    def __init__(self,
                 num_features_list,
                 eps=1e-5,
                 momentum=0.1,
                 affine=True,
                 track_running_stats=True):
        super(DSBatchNorm1d, self).__init__()
        self.out_channels_list = num_features_list
        self.aux_bn = nn.ModuleList([
            nn.BatchNorm1d(channel, affine=False) for channel in
            self.out_channels_list[:-1]])
        self.aux_bn.append(nn.BatchNorm1d(self.out_channels_list[-1],
                                          eps=eps,
                                          momentum=momentum,
                                          affine=affine))
        self.affine = affine
        self.channel_choice = -1
        self.my_mode = 'largest'

    def set_zero_weight(self):
        """将最大档位的 BN weight 置零，用于初始化残差模块"""
        if self.affine:
            nn.init.zeros_(self.aux_bn[-1].weight)

    def forward(self, x):
        self.running_inc = x.size(1)

        if self.my_mode == 'dynamic' and isinstance(self.channel_choice, tuple):
            self.channel_choice, idx = self.channel_choice
            running_mean = torch.zeros_like(self.aux_bn[-1].running_mean).repeat(len(self.out_channels_list), 1)
            running_var = torch.zeros_like(self.aux_bn[-1].running_var).repeat(len(self.out_channels_list), 1)
            for i in range(len(self.out_channels_list)):
                running_mean[i, :self.out_channels_list[i]] += self.aux_bn[i].running_mean
                running_var[i, :self.out_channels_list[i]] += self.aux_bn[i].running_var
            running_mean = torch.matmul(self.channel_choice, running_mean)[..., None].expand_as(x)
            running_var = torch.matmul(self.channel_choice, running_var)[..., None].expand_as(x)
            weight = self.aux_bn[-1].weight[:self.running_inc] if self.affine else None
            bias = self.aux_bn[-1].bias[:self.running_inc] if self.affine else None

            x = (x - running_mean) / torch.sqrt(running_var + self.aux_bn[-1].eps)
            x = x * weight[..., None].expand_as(x) + bias[..., None].expand_as(x)
            return apply_differentiable_gate_channel(x, self.channel_choice, self.out_channels_list)

        else:
            idx = self.out_channels_list.index(self.running_inc)
            running_mean = self.aux_bn[idx].running_mean
            running_var = self.aux_bn[idx].running_var
            weight = self.aux_bn[-1].weight[:self.running_inc] if self.affine else None
            bias = self.aux_bn[-1].bias[:self.running_inc] if self.affine else None
            return F.batch_norm(x,
                                running_mean,
                                running_var,
                                weight,
                                bias,
                                self.training,
                                self.aux_bn[-1].momentum,
                                self.aux_bn[-1].eps)

class DSLinear(nn.Linear):
    """动态线性层，支持 channel_choice 动态选择输入/输出特征数"""
    def __init__(self,
                 in_features_list,
                 out_features_list,
                 bias=True):
        if not isinstance(in_features_list, (list, tuple)):
            in_features_list = [in_features_list]
        if not isinstance(out_features_list, (list, tuple)):
            out_features_list = [out_features_list]
        super(DSLinear, self).__init__(
            in_features=in_features_list[-1],
            out_features=out_features_list[-1],
            bias=bias)
        self.in_channels_list = in_features_list
        self.out_channels_list = out_features_list
        self.channel_choice = -1
        self.in_chn_static = len(in_features_list) == 1
        self.out_chn_static = len(out_features_list) == 1
        self.running_inc = self.in_features
        self.running_outc = self.out_features
        self.my_mode = 'largest'
        self.in_channels_list_tensor = torch.from_numpy(
            np.array(self.in_channels_list)).float().cuda()
        self.out_channels_list_tensor = torch.from_numpy(
            np.array(self.out_channels_list)).float().cuda()

    def forward(self, x):
        if self.my_mode == 'dynamic' and isinstance(self.channel_choice, tuple):
            weight = self.weight
            bias = self.bias
            if not self.in_chn_static:
                if isinstance(self.channel_choice, int):
                    self.running_inc = self.in_channels_list[self.channel_choice]
                    weight = self.weight[:, :self.running_inc]
                else:
                    self.running_inc = torch.matmul(self.channel_choice[0], self.in_channels_list_tensor)

            if not self.out_chn_static:
                if isinstance(self.channel_choice, int):
                    self.running_outc = self.out_channels_list[self.channel_choice]
                    bias = self.bias[:self.running_outc] if self.bias is not None else None
                else:
                    self.running_outc = torch.matmul(self.channel_choice[0], self.out_channels_list_tensor)

            output = F.linear(x, weight, bias)
            if not self.out_chn_static:
                output = apply_differentiable_gate_channel(output,
                                                           self.channel_choice[0],
                                                           self.out_channels_list,layer_type='linear')
            self.channel_choice = -1
            return output
        else:
            if not self.in_chn_static:
                self.running_inc = x.size(-1)
            if not self.out_chn_static:
                self.running_outc = self.out_channels_list[self.channel_choice]
            else:
                self.running_outc = self.out_channels_list[-1]
            weight = self.weight[:self.running_outc, :self.running_inc]
            bias = self.bias[:self.running_outc] if self.bias is not None else None
            self.channel_choice = -1
            return F.linear(x, weight, bias)
if __name__ == '__main__':
    a = DSLinear(2, [2, 3]).cuda()
    a.channel_choice = 0
    d = torch.rand(4, 2).cuda()
    out1 = a(d)
    print(out1.shape)

class DSNonDynamicallyQuantizableLinear(DSLinear):
    """非动态量化线性层，继承自 DSLinear，用于量化场景"""
    def __init__(self,
                 in_features_list,
                 out_features_list,
                 bias=True):
        if not isinstance(in_features_list, (list, tuple)):
            in_features_list = [in_features_list]
        if not isinstance(out_features_list, (list, tuple)):
            out_features_list = [out_features_list]
        super(DSNonDynamicallyQuantizableLinear, self).__init__(
            in_features_list=in_features_list,
            out_features_list=out_features_list,
            bias=bias)

class DSAdaptiveAvgPool2d(nn.AdaptiveAvgPool2d):
    """动态 2D 自适应均值池化，支持 channel_choice 动态选择通道数"""
    def __init__(self, output_size, channel_list):
        super(DSAdaptiveAvgPool2d, self).__init__(output_size=output_size)
        self.in_channels_list = channel_list
        self.channel_choice = -1
        self.my_mode = 'largest'
        self.in_channels_list_tensor = torch.from_numpy(
            np.array(self.in_channels_list)).float().cuda()

    def forward(self, x):
        if self.my_mode == 'dynamic':
            if isinstance(self.channel_choice, tuple):
                self.channel_choice = self.channel_choice[0]
                self.running_inc = torch.matmul(self.channel_choice, self.in_channels_list_tensor)
            else:
                self.running_inc = self.in_channels_list[self.channel_choice]
        else:
            self.running_inc = x.size(1)
        self.channel_choice = -1
        return super(DSAdaptiveAvgPool2d, self).forward(input=x)

class DSAdaptiveAvgPool1d(nn.AdaptiveAvgPool1d):
    """动态 1D 自适应均值池化，支持 channel_choice 动态选择通道数"""
    def __init__(self, output_size, channel_list):
        super(DSAdaptiveAvgPool1d, self).__init__(output_size=output_size)
        self.in_channels_list = channel_list
        self.channel_choice = -1
        self.my_mode = 'largest'
        self.in_channels_list_tensor = torch.from_numpy(
            np.array(self.in_channels_list)).float().cuda()

    def forward(self, x):
        if self.my_mode == 'dynamic':
            if isinstance(self.channel_choice, tuple):
                self.channel_choice = self.channel_choice[0]
                self.running_inc = torch.matmul(self.channel_choice, self.in_channels_list_tensor)
            else:
                self.running_inc = self.in_channels_list[self.channel_choice]
        else:
            self.running_inc = x.size(1)
        self.channel_choice = -1
        return super(DSAdaptiveAvgPool1d, self).forward(input=x)

class DSAvgPool2d(nn.AvgPool2d):
    """动态 2D 平均池化，支持 channel_choice 动态选择通道数"""
    def __init__(self, kernel_size, stride, channel_list, padding=0, dilation=1, ceil_mode=True,
                 count_include_pad=False):
        super(DSAvgPool2d, self).__init__(kernel_size=kernel_size, stride=stride, padding=padding,
                                          ceil_mode=ceil_mode, count_include_pad=count_include_pad, dilation=dilation)
        self.in_channels_list = channel_list
        self.channel_choice = -1
        self.my_mode = 'largest'
        self.in_channels_list_tensor = torch.from_numpy(
            np.array(self.in_channels_list)).float().cuda()

    def forward(self, x):
        if self.my_mode == 'dynamic':
            if isinstance(self.channel_choice, tuple):
                self.channel_choice = self.channel_choice[0]
                self.running_inc = torch.matmul(self.channel_choice, self.in_channels_list_tensor)
            else:
                self.running_inc = self.in_channels_list[self.channel_choice]
        else:
            self.running_inc = x.size(1)
        self.channel_choice = -1
        return super(DSAvgPool2d, self).forward(input=x)


class DSAvgPool1d(nn.AvgPool1d):
    """动态 1D 平均池化，支持 channel_choice 动态选择通道数"""
    def __init__(self, kernel_size, stride, channel_list, padding=0, dilation=1, ceil_mode=True,
                 count_include_pad=False):
        super(DSAvgPool1d, self).__init__(kernel_size=kernel_size, stride=stride, padding=padding,
                                          ceil_mode=ceil_mode, count_include_pad=count_include_pad, dilation=dilation)
        self.in_channels_list = channel_list
        self.channel_choice = -1
        self.my_mode = 'largest'
        self.in_channels_list_tensor = torch.from_numpy(
            np.array(self.in_channels_list)).float().cuda()

    def forward(self, x):
        if self.my_mode == 'dynamic':
            if isinstance(self.channel_choice, tuple):
                self.channel_choice = self.channel_choice[0]
                self.running_inc = torch.matmul(self.channel_choice, self.in_channels_list_tensor)
            else:
                self.running_inc = self.in_channels_list[self.channel_choice]
        else:
            self.running_inc = x.size(1)
        self.channel_choice = -1
        return super(DSAvgPool1d, self).forward(input=x)

class DSMaxPool2d(nn.MaxPool2d):
    """动态 2D 最大池化，支持 channel_choice 动态选择通道数"""
    def __init__(self, kernel_size, stride, channel_list, padding=0, dilation=1, ceil_mode=True,return_indices = False):
        super(DSMaxPool2d, self).__init__(kernel_size=kernel_size, stride=stride, padding=padding, dilation=dilation,
                                          ceil_mode=ceil_mode,return_indices = return_indices)
        self.in_channels_list = channel_list
        self.channel_choice = -1
        self.my_mode = 'largest'
        self.in_channels_list_tensor = torch.from_numpy(
            np.array(self.in_channels_list)).float().cuda()

    def forward(self, x):
        if self.my_mode == 'dynamic':
            if isinstance(self.channel_choice, tuple):
                self.channel_choice = self.channel_choice[0]
                self.running_inc = torch.matmul(self.channel_choice, self.in_channels_list_tensor)
            else:
                self.running_inc = self.in_channels_list[self.channel_choice]
        else:
            self.running_inc = x.size(1)
        self.channel_choice = -1
        return super(DSMaxPool2d, self).forward(input=x)


class DSMaxPool1d(nn.MaxPool1d):
    """动态 1D 最大池化，支持 channel_choice 动态选择通道数"""
    def __init__(self, kernel_size, stride, channel_list, padding=0, dilation=1, ceil_mode=True,return_indices = False):
        super(DSMaxPool1d, self).__init__(kernel_size=kernel_size, stride=stride, padding=padding, dilation=dilation,
                                          ceil_mode=ceil_mode,return_indices = return_indices)
        self.in_channels_list = channel_list
        self.channel_choice = -1
        self.my_mode = 'largest'
        self.in_channels_list_tensor = torch.from_numpy(
            np.array(self.in_channels_list)).float().cuda()

    def forward(self, x):
        if self.my_mode == 'dynamic':
            if isinstance(self.channel_choice, tuple):
                self.channel_choice = self.channel_choice[0]
                self.running_inc = torch.matmul(self.channel_choice, self.in_channels_list_tensor)
            else:
                self.running_inc = self.in_channels_list[self.channel_choice]
        else:
            self.running_inc = x.size(1)
        self.channel_choice = -1
        return super(DSMaxPool1d, self).forward(input=x)

class DSMaxUnpool2d(nn.MaxUnpool2d):
    """动态 2D 最大反池化，支持 channel_choice 动态选择通道数"""
    def __init__(self, kernel_size, stride, channel_list, padding=0, dilation=1, ceil_mode=True,return_indices = False,output_size=None):
        super(DSMaxUnpool2d, self).__init__(kernel_size=kernel_size, stride=stride, padding=padding, dilation=dilation,
                                          ceil_mode=ceil_mode,return_indices = return_indices, output_size = output_size)
        self.in_channels_list = channel_list
        self.channel_choice = -1
        self.my_mode = 'largest'
        self.in_channels_list_tensor = torch.from_numpy(
            np.array(self.in_channels_list)).float().cuda()

    def forward(self, x):
        if self.my_mode == 'dynamic':
            if isinstance(self.channel_choice, tuple):
                self.channel_choice = self.channel_choice[0]
                self.running_inc = torch.matmul(self.channel_choice, self.in_channels_list_tensor)
            else:
                self.running_inc = self.in_channels_list[self.channel_choice]
        else:
            self.running_inc = x.size(1)
        self.channel_choice = -1
        return super(DSMaxUnpool2d, self).forward(input=x)

class DSMaxUnpool1d(nn.MaxUnpool1d):
    """动态 1D 最大反池化，支持 channel_choice 动态选择通道数"""
    def __init__(self, kernel_size, stride, channel_list, padding=0, dilation=1, ceil_mode=True,return_indices = False, output_size=None):
        super(DSMaxUnpool1d, self).__init__(kernel_size=kernel_size, stride=stride, padding=padding, dilation=dilation,
                                          ceil_mode=ceil_mode,return_indices = return_indices, output_size = output_size)
        self.in_channels_list = channel_list
        self.channel_choice = -1
        self.my_mode = 'largest'
        self.in_channels_list_tensor = torch.from_numpy(
            np.array(self.in_channels_list)).float().cuda()

    def forward(self, x):
        if self.my_mode == 'dynamic':
            if isinstance(self.channel_choice, tuple):
                self.channel_choice = self.channel_choice[0]
                self.running_inc = torch.matmul(self.channel_choice, self.in_channels_list_tensor)
            else:
                self.running_inc = self.in_channels_list[self.channel_choice]
        else:
            self.running_inc = x.size(1)
        self.channel_choice = -1
        return super(DSMaxUnpool1d, self).forward(input=x)

class DSLayerNorm(nn.LayerNorm):
    """动态 LayerNorm，支持 channel_choice 动态选择归一化通道数"""
    def __init__(self, normalized_shape, eps= 1e-5, elementwise_affine= True,
                 device=None, dtype=None,channel_list=None):
        super(DSLayerNorm, self).__init__(normalized_shape=normalized_shape, eps= eps, elementwise_affine= elementwise_affine,
                 device=device, dtype=dtype)
        self.in_channels_list = channel_list
        self.channel_choice = -1
        self.my_mode = 'largest'
        self.in_channels_list_tensor = torch.from_numpy(
            np.array(self.in_channels_list)).float().cuda()

    def forward(self, x):
        if self.my_mode == 'dynamic':
            if isinstance(self.channel_choice, tuple):
                self.channel_choice = self.channel_choice[0]
                self.running_inc = torch.matmul(self.channel_choice, self.in_channels_list_tensor)
            else:
                self.running_inc = self.in_channels_list[self.channel_choice]
        else:
            self.running_inc = x.size(1)
        return apply_differentiable_gate_channel(super(DSLayerNorm, self).forward(input=x),
                                                 channel_gate=self.channel_choice, channel_list=self.in_channels_list, layer_type='conv')