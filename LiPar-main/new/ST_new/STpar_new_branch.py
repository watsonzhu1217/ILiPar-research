from torch import nn
import torch
from collections import OrderedDict
import numpy as np
import time
from torchinfo import summary
from torchinfo import ColumnSettings


class ConvBNReLU(nn.Sequential):
    def __init__(self, in_channel, out_channel, kernel_size=3, stride=1, groups=1):
        # group如果等于输入特征模型的深度，则为DW卷积
        padding = (kernel_size - 1) // 2
        super(ConvBNReLU, self).__init__(
            nn.Conv2d(in_channel, out_channel, kernel_size, stride, padding, groups=groups, bias=False),
            nn.BatchNorm2d(out_channel),
            nn.ReLU6(inplace=True)
        )
class ConvBN(nn.Sequential):
    def __init__(self, in_channel, out_channel, kernel_size=3, stride=1, groups=1):
        # group如果等于输入特征模型的深度，则为DW卷积
        padding = (kernel_size - 1) // 2
        super(ConvBN, self).__init__(
            nn.Conv2d(in_channel, out_channel, kernel_size, stride, padding, groups=groups, bias=False),
            nn.BatchNorm2d(out_channel)
        )
def conv_bn(in_channels, out_channels, kernel_size=3, stride=1, padding=1, groups=1):
    result = nn.Sequential()
    result.add_module('conv', nn.Conv2d(in_channels=in_channels, out_channels=out_channels,
                                        kernel_size=kernel_size, stride=stride, padding=padding,
                                        groups=groups, bias=False))
    result.add_module('bn', nn.BatchNorm2d(num_features=out_channels))
    return result

class CBRblock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3,
                 stride=1, padding=1, groups=1, deploy=False):
        super(CBRblock, self).__init__()
        padding = (kernel_size - 1) // 2
        self.deploy = deploy
        self.groups = groups
        self.in_channels = in_channels
        self.nonlinearity = nn.ReLU6(inplace=True)

        if deploy:
            self.rbr_reparam = nn.Conv2d(in_channels=in_channels, out_channels=out_channels,
                                         kernel_size=kernel_size, stride=stride,
                                         padding=padding,groups=groups,
                                         bias=True)

        else:
            self.rbr_identity = nn.BatchNorm2d(num_features=in_channels) \
                if out_channels == in_channels and stride == 1 else None
            self.rbr_dense = conv_bn(in_channels=in_channels, out_channels=out_channels, kernel_size=kernel_size,
                                     stride=stride, padding=padding, groups=groups)
            self.rbr_1x1 = conv_bn(in_channels=in_channels, out_channels=out_channels, kernel_size=1,
                                   stride=stride, padding=0, groups=groups)

    def forward(self, inputs):
        if hasattr(self, 'rbr_reparam'):
            #print("chong ",inputs.shape)
            #print("chong ", self.rbr_reparam.kernel_size, self.rbr_reparam.stride, self.rbr_reparam.padding)
            #print("chong ",self.rbr_reparam(inputs).shape)
            return self.nonlinearity(self.rbr_reparam(inputs))

        if self.rbr_identity is None:
            id_out = 0
        else:
            id_out = self.rbr_identity(inputs)

        #print("3x3",self.rbr_dense(inputs).shape)
        #print("1x1",self.rbr_1x1(inputs).shape)
        #print("id", id_out)

        return self.nonlinearity(self.rbr_dense(inputs) + self.rbr_1x1(inputs) + id_out)

    def get_equivalent_kernel_bias(self):
        kernel3x3, bias3x3 = self._fuse_bn_tensor(self.rbr_dense)
        kernel1x1, bias1x1 = self._fuse_bn_tensor(self.rbr_1x1)
        kernelid, biasid = self._fuse_bn_tensor(self.rbr_identity)
        return kernel3x3 + self._pad_1x1_to_3x3_tensor(kernel1x1) + kernelid, bias3x3 + bias1x1 + biasid

    def _pad_1x1_to_3x3_tensor(self, kernel1x1):
        if kernel1x1 is None:
            return 0
        else:
            return torch.nn.functional.pad(kernel1x1, [1, 1, 1, 1])

    def _fuse_bn_tensor(self, branch):
        if branch is None:
            return 0, 0
        if isinstance(branch, nn.Sequential):
            kernel = branch.conv.weight
            running_mean = branch.bn.running_mean
            running_var = branch.bn.running_var
            gamma = branch.bn.weight
            beta = branch.bn.bias
            eps = branch.bn.eps
        else:
            assert isinstance(branch, nn.BatchNorm2d)
            if not hasattr(self, 'id_tensor'):
                input_dim = self.in_channels // self.groups
                kernel_value = np.zeros((self.in_channels, input_dim, 3, 3), dtype=np.float32)
                for i in range(self.in_channels):
                    kernel_value[i, i % input_dim, 1, 1] = 1
                self.id_tensor = torch.from_numpy(kernel_value).to(branch.weight.device)
            kernel = self.id_tensor
            running_mean = branch.running_mean
            running_var = branch.running_var
            gamma = branch.weight
            beta = branch.bias
            eps = branch.eps
        std = (running_var + eps).sqrt()
        t = (gamma / std).reshape(-1, 1, 1, 1)
        return kernel * t, beta - running_mean * gamma / std

    def switch_to_deploy(self):
        if hasattr(self, 'rbr_reparam'):
            return
        kernel, bias = self.get_equivalent_kernel_bias()
        self.rbr_reparam = nn.Conv2d(in_channels=self.rbr_dense.conv.in_channels,
                                     out_channels=self.rbr_dense.conv.out_channels,
                                     kernel_size=self.rbr_dense.conv.kernel_size, stride=self.rbr_dense.conv.stride,
                                     padding=self.rbr_dense.conv.padding,
                                     groups=self.rbr_dense.conv.groups, bias=True)
        self.rbr_reparam.weight.data = kernel
        self.rbr_reparam.bias.data = bias
        for para in self.parameters():
            para.detach_()
        self.__delattr__('rbr_dense')
        self.__delattr__('rbr_1x1')
        if hasattr(self, 'rbr_identity'):
            self.__delattr__('rbr_identity')
        if hasattr(self, 'id_tensor'):
            self.__delattr__('id_tensor')
        self.deploy = True

class ParST_051(nn.Module):
    def __init__(self, input_size,hidden_size,num_layers,num_classes=1000, init_weights=False):
        super(ParST_051, self).__init__()
        # self.input_size = input_size
        # self.hidden_size = hidden_size
        # self.num_layers = num_layers
        # self.gru = nn.GRU(input_size, hidden_size, num_layers, batch_first=True)
        # self.fc1 = nn.Linear(hidden_size, num_classes)

        self.branch1 = nn.Sequential(OrderedDict(
            conv1=ConvBNReLU(3, 32, kernel_size=1),
            # conv1=CBRblock(3, 64, kernel_size=1),
            conv2=CBRblock(32, 32, stride=8, padding=1, groups=32)
        )
        )
        # self.branch2 = nn.Sequential(OrderedDict(
        #     conv1=ConvBNReLU(3, 64, kernel_size=1),
        #     conv2=CBRblock(64, 64, stride=4, padding=1, groups=64),
        #     conv3=ConvBN(64, 128, kernel_size=1),
        #     conv4=CBRblock(128, 128, stride=2, padding=1, groups=128)
        # )
        # )
        # self.branch3 = nn.Sequential(OrderedDict(
        #     conv1=ConvBNReLU(3, 16, kernel_size=1),
        #     conv2=CBRblock(16, 16, stride=2, padding=1, groups=16),
        #     conv3=ConvBN(16, 48, kernel_size=1),
        #     conv4=CBRblock(48, 48, stride=2, padding=1, groups=48),
        #     conv5=ConvBN(48, 96, kernel_size=1),
        #     conv6=CBRblock(96, 96, stride=2, padding=1, groups=96)
        # )
        # )
        # self.conv = ConvBN(256, 64)
        # self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        # self.dropout = nn.Dropout(0.5)
        # self.fc2 = nn.Linear(64, num_classes)
        if init_weights:
            self._initialize_weights()

    def forward(self, x):
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        # y = x.reshape(-1, 27, self.input_size)
        # # h0 = torch.zeros(self.num_layers, y.size(0), self.hidden_size)#训练
        # h0 = torch.zeros(self.num_layers, y.size(0), self.hidden_size).to(device)  # 验证
        # starttime = torch.cuda.Event(enable_timing=True)
        # endtime = torch.cuda.Event(enable_timing=True)
        # starttime.record()
        # y, _ = self.gru(y, h0)
        # endtime.record()
        # torch.cuda.synchronize()
        # timetime = starttime.elapsed_time(endtime)
        # y = self.fc1(y[:, -1, :])

        branch1 = self.branch1(x)
        # branch2 = self.branch2(x)
        # branch3 = self.branch3(x)

        #outputs = [branch1, branch2, branch3]
        # x = torch.cat(outputs, 1)  # 在channel纬度上进行合并，1是channel的下标
        # x = self.conv(x)
        # x = self.avgpool(x)
        # x = torch.flatten(x, 1)
        # x = self.dropout(x)
        # x = self.fc2(x)
        # out = torch.mul(x + y, 0.5)
        # return out,timetime
        return branch1

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                #if m.bias is not None:
                 #   nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)

    def switch_to_deploy(self):
        self.branch1.conv2.switch_to_deploy()
        # self.branch2.conv2.switch_to_deploy()
        # self.branch2.conv4.switch_to_deploy()
        # self.branch3.conv2.switch_to_deploy()
        # self.branch3.conv4.switch_to_deploy()
        # self.branch3.conv6.switch_to_deploy()

class ParST_052(nn.Module):
    def __init__(self, input_size,hidden_size,num_layers,num_classes=1000, init_weights=False):
        super(ParST_052, self).__init__()
        # self.input_size = input_size
        # self.hidden_size = hidden_size
        # self.num_layers = num_layers
        # self.gru = nn.GRU(input_size, hidden_size, num_layers, batch_first=True)
        # self.fc1 = nn.Linear(hidden_size, num_classes)

        # self.branch1 = nn.Sequential(OrderedDict(
        #     conv1=ConvBNReLU(3, 32, kernel_size=1),
        #     # conv1=CBRblock(3, 64, kernel_size=1),
        #     conv2=CBRblock(32, 32, stride=8, padding=1, groups=32)
        # )
        # )
        self.branch2 = nn.Sequential(OrderedDict(
            conv1=ConvBNReLU(3, 64, kernel_size=1),
            conv2=CBRblock(64, 64, stride=4, padding=1, groups=64),
            conv3=ConvBN(64, 128, kernel_size=1),
            conv4=CBRblock(128, 128, stride=2, padding=1, groups=128)
        )
        )
        # self.branch3 = nn.Sequential(OrderedDict(
        #     conv1=ConvBNReLU(3, 16, kernel_size=1),
        #     conv2=CBRblock(16, 16, stride=2, padding=1, groups=16),
        #     conv3=ConvBN(16, 48, kernel_size=1),
        #     conv4=CBRblock(48, 48, stride=2, padding=1, groups=48),
        #     conv5=ConvBN(48, 96, kernel_size=1),
        #     conv6=CBRblock(96, 96, stride=2, padding=1, groups=96)
        # )
        # )
        # self.conv = ConvBN(256, 64)
        # self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        # self.dropout = nn.Dropout(0.5)
        # self.fc2 = nn.Linear(64, num_classes)
        if init_weights:
            self._initialize_weights()

    def forward(self, x):
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        # y = x.reshape(-1, 27, self.input_size)
        # # h0 = torch.zeros(self.num_layers, y.size(0), self.hidden_size)#训练
        # h0 = torch.zeros(self.num_layers, y.size(0), self.hidden_size).to(device)  # 验证
        # starttime = torch.cuda.Event(enable_timing=True)
        # endtime = torch.cuda.Event(enable_timing=True)
        # starttime.record()
        # y, _ = self.gru(y, h0)
        # endtime.record()
        # torch.cuda.synchronize()
        # timetime = starttime.elapsed_time(endtime)
        # y = self.fc1(y[:, -1, :])

        # branch1 = self.branch1(x)
        branch2 = self.branch2(x)
        # branch3 = self.branch3(x)

        #outputs = [branch1, branch2, branch3]
        # x = torch.cat(outputs, 1)  # 在channel纬度上进行合并，1是channel的下标
        # x = self.conv(x)
        # x = self.avgpool(x)
        # x = torch.flatten(x, 1)
        # x = self.dropout(x)
        # x = self.fc2(x)
        # out = torch.mul(x + y, 0.5)
        # return out,timetime
        return branch2

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                #if m.bias is not None:
                 #   nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)

    def switch_to_deploy(self):
        # self.branch1.conv2.switch_to_deploy()
        self.branch2.conv2.switch_to_deploy()
        self.branch2.conv4.switch_to_deploy()
        # self.branch3.conv2.switch_to_deploy()
        # self.branch3.conv4.switch_to_deploy()
        # self.branch3.conv6.switch_to_deploy()

class ParST_053(nn.Module):
    def __init__(self, input_size,hidden_size,num_layers,num_classes=1000, init_weights=False):
        super(ParST_053, self).__init__()
        # self.input_size = input_size
        # self.hidden_size = hidden_size
        # self.num_layers = num_layers
        # self.gru = nn.GRU(input_size, hidden_size, num_layers, batch_first=True)
        # self.fc1 = nn.Linear(hidden_size, num_classes)

        # self.branch1 = nn.Sequential(OrderedDict(
        #     conv1=ConvBNReLU(3, 32, kernel_size=1),
        #     # conv1=CBRblock(3, 64, kernel_size=1),
        #     conv2=CBRblock(32, 32, stride=8, padding=1, groups=32)
        # )
        # )
        # self.branch2 = nn.Sequential(OrderedDict(
        #     conv1=ConvBNReLU(3, 64, kernel_size=1),
        #     conv2=CBRblock(64, 64, stride=4, padding=1, groups=64),
        #     conv3=ConvBN(64, 128, kernel_size=1),
        #     conv4=CBRblock(128, 128, stride=2, padding=1, groups=128)
        # )
        # )
        self.branch3 = nn.Sequential(OrderedDict(
            conv1=ConvBNReLU(3, 16, kernel_size=1),
            conv2=CBRblock(16, 16, stride=2, padding=1, groups=16),
            conv3=ConvBN(16, 48, kernel_size=1),
            conv4=CBRblock(48, 48, stride=2, padding=1, groups=48),
            conv5=ConvBN(48, 96, kernel_size=1),
            conv6=CBRblock(96, 96, stride=2, padding=1, groups=96)
        )
        )
        # self.conv = ConvBN(256, 64)
        # self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        # self.dropout = nn.Dropout(0.5)
        # self.fc2 = nn.Linear(64, num_classes)
        if init_weights:
            self._initialize_weights()

    def forward(self, x):
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        # y = x.reshape(-1, 27, self.input_size)
        # # h0 = torch.zeros(self.num_layers, y.size(0), self.hidden_size)#训练
        # h0 = torch.zeros(self.num_layers, y.size(0), self.hidden_size).to(device)  # 验证
        # starttime = torch.cuda.Event(enable_timing=True)
        # endtime = torch.cuda.Event(enable_timing=True)
        # starttime.record()
        # y, _ = self.gru(y, h0)
        # endtime.record()
        # torch.cuda.synchronize()
        # timetime = starttime.elapsed_time(endtime)
        # y = self.fc1(y[:, -1, :])

        # branch1 = self.branch1(x)
        # branch2 = self.branch2(x)
        branch3 = self.branch3(x)

        #outputs = [branch1, branch2, branch3]
        # x = torch.cat(outputs, 1)  # 在channel纬度上进行合并，1是channel的下标
        # x = self.conv(x)
        # x = self.avgpool(x)
        # x = torch.flatten(x, 1)
        # x = self.dropout(x)
        # x = self.fc2(x)
        # out = torch.mul(x + y, 0.5)
        # return out,timetime
        return branch3

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                #if m.bias is not None:
                 #   nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)

    def switch_to_deploy(self):
        # self.branch1.conv2.switch_to_deploy()
        # self.branch2.conv2.switch_to_deploy()
        # self.branch2.conv4.switch_to_deploy()
        self.branch3.conv2.switch_to_deploy()
        self.branch3.conv4.switch_to_deploy()
        self.branch3.conv6.switch_to_deploy()

class ParST_054(nn.Module):
    def __init__(self, input_size,hidden_size,num_layers,num_classes=1000, init_weights=False):
        super(ParST_054, self).__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.gru = nn.GRU(input_size, hidden_size, num_layers, batch_first=True)
        self.fc1 = nn.Linear(hidden_size, num_classes)

        # self.branch1 = nn.Sequential(OrderedDict(
        #     conv1=ConvBNReLU(3, 32, kernel_size=1),
        #     # conv1=CBRblock(3, 64, kernel_size=1),
        #     conv2=CBRblock(32, 32, stride=8, padding=1, groups=32)
        # )
        # )
        # self.branch2 = nn.Sequential(OrderedDict(
        #     conv1=ConvBNReLU(3, 64, kernel_size=1),
        #     conv2=CBRblock(64, 64, stride=4, padding=1, groups=64),
        #     conv3=ConvBN(64, 128, kernel_size=1),
        #     conv4=CBRblock(128, 128, stride=2, padding=1, groups=128)
        # )
        # )
        # self.branch3 = nn.Sequential(OrderedDict(
        #     conv1=ConvBNReLU(3, 16, kernel_size=1),
        #     conv2=CBRblock(16, 16, stride=2, padding=1, groups=16),
        #     conv3=ConvBN(16, 48, kernel_size=1),
        #     conv4=CBRblock(48, 48, stride=2, padding=1, groups=48),
        #     conv5=ConvBN(48, 96, kernel_size=1),
        #     conv6=CBRblock(96, 96, stride=2, padding=1, groups=96)
        # )
        # )
        # self.conv = ConvBN(256, 64)
        # self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        # self.dropout = nn.Dropout(0.5)
        # self.fc2 = nn.Linear(64, num_classes)
        if init_weights:
            self._initialize_weights()

    def forward(self, x):
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        y = x.reshape(-1, 27, self.input_size)
        # h0 = torch.zeros(self.num_layers, y.size(0), self.hidden_size)#训练
        h0 = torch.zeros(self.num_layers, y.size(0), self.hidden_size).to(device)  # 验证
        y, _ = self.gru(y, h0)
        y = self.fc1(y[:, -1, :])

        # branch1 = self.branch1(x)
        # branch2 = self.branch2(x)
        # branch3 = self.branch3(x)

        #outputs = [branch1, branch2, branch3]
        # x = torch.cat(outputs, 1)  # 在channel纬度上进行合并，1是channel的下标
        # x = self.conv(x)
        # x = self.avgpool(x)
        # x = torch.flatten(x, 1)
        # x = self.dropout(x)
        # x = self.fc2(x)
        # out = torch.mul(x + y, 0.5)
        # return out,timetime
        return y

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                #if m.bias is not None:
                 #   nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)

class ParST_055(nn.Module):
    def __init__(self, input_size,hidden_size,num_layers,num_classes=1000, init_weights=False):
        super(ParST_055, self).__init__()
        # self.input_size = input_size
        # self.hidden_size = hidden_size
        # self.num_layers = num_layers
        # self.gru = nn.GRU(input_size, hidden_size, num_layers, batch_first=True)
        # self.fc1 = nn.Linear(hidden_size, num_classes)

        # self.branch1 = nn.Sequential(OrderedDict(
        #     conv1=ConvBNReLU(3, 32, kernel_size=1),
        #     # conv1=CBRblock(3, 64, kernel_size=1),
        #     conv2=CBRblock(32, 32, stride=8, padding=1, groups=32)
        # )
        # )
        # self.branch2 = nn.Sequential(OrderedDict(
        #     conv1=ConvBNReLU(3, 64, kernel_size=1),
        #     conv2=CBRblock(64, 64, stride=4, padding=1, groups=64),
        #     conv3=ConvBN(64, 128, kernel_size=1),
        #     conv4=CBRblock(128, 128, stride=2, padding=1, groups=128)
        # )
        # )
        # self.branch3 = nn.Sequential(OrderedDict(
        #     conv1=ConvBNReLU(3, 16, kernel_size=1),
        #     conv2=CBRblock(16, 16, stride=2, padding=1, groups=16),
        #     conv3=ConvBN(16, 48, kernel_size=1),
        #     conv4=CBRblock(48, 48, stride=2, padding=1, groups=48),
        #     conv5=ConvBN(48, 96, kernel_size=1),
        #     conv6=CBRblock(96, 96, stride=2, padding=1, groups=96)
        # )
        # )
        self.conv = ConvBN(256, 64)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.dropout = nn.Dropout(0.5)
        self.fc2 = nn.Linear(64, num_classes)
        if init_weights:
            self._initialize_weights()

    def forward(self, x):
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        # y = x.reshape(-1, 27, self.input_size)
        # # h0 = torch.zeros(self.num_layers, y.size(0), self.hidden_size)#训练
        # h0 = torch.zeros(self.num_layers, y.size(0), self.hidden_size).to(device)  # 验证
        # y, _ = self.gru(y, h0)
        # y = self.fc1(y[:, -1, :])

        # branch1 = self.branch1(x)
        # branch2 = self.branch2(x)
        # branch3 = self.branch3(x)

        #outputs = [branch1, branch2, branch3]
        # x = torch.cat(outputs, 1)  # 在channel纬度上进行合并，1是channel的下标
        x = self.conv(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.dropout(x)
        x = self.fc2(x)
        # out = torch.mul(x + y, 0.5)
        # return out,timetime
        return x

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                #if m.bias is not None:
                 #   nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)

class ParST_050(nn.Module):
    def __init__(self, input_size,hidden_size,num_layers,num_classes=1000, init_weights=False):
        super(ParST_050, self).__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.gru = nn.GRU(input_size, hidden_size, num_layers, batch_first=True)
        self.fc1 = nn.Linear(hidden_size, num_classes)

        self.branch1 = nn.Sequential(OrderedDict(
            conv1=ConvBNReLU(3, 32, kernel_size=1),
            # conv1=CBRblock(3, 64, kernel_size=1),
            conv2=CBRblock(32, 32, stride=8, padding=1, groups=32)
        )
        )
        self.branch2 = nn.Sequential(OrderedDict(
            conv1=ConvBNReLU(3, 64, kernel_size=1),
            conv2=CBRblock(64, 64, stride=4, padding=1, groups=64),
            conv3=ConvBN(64, 128, kernel_size=1),
            conv4=CBRblock(128, 128, stride=2, padding=1, groups=128)
        )
        )
        self.branch3 = nn.Sequential(OrderedDict(
            conv1=ConvBNReLU(3, 16, kernel_size=1),
            conv2=CBRblock(16, 16, stride=2, padding=1, groups=16),
            conv3=ConvBN(16, 48, kernel_size=1),
            conv4=CBRblock(48, 48, stride=2, padding=1, groups=48),
            conv5=ConvBN(48, 96, kernel_size=1),
            conv6=CBRblock(96, 96, stride=2, padding=1, groups=96)
        )
        )
        self.conv = ConvBN(256, 64)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.dropout = nn.Dropout(0.5)
        self.fc2 = nn.Linear(64, num_classes)
        if init_weights:
            self._initialize_weights()

    def forward(self, x):
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        y = x.reshape(-1, 27, self.input_size)
        # h0 = torch.zeros(self.num_layers, y.size(0), self.hidden_size)#训练
        h0 = torch.zeros(self.num_layers, y.size(0), self.hidden_size).to(device)  # 验证
        starttime = torch.cuda.Event(enable_timing=True)
        endtime = torch.cuda.Event(enable_timing=True)
        starttime.record()
        y, _ = self.gru(y, h0)
        endtime.record()
        torch.cuda.synchronize()
        timetime = starttime.elapsed_time(endtime)
        y = self.fc1(y[:, -1, :])

        branch1 = self.branch1(x)
        branch2 = self.branch2(x)
        branch3 = self.branch3(x)

        outputs = [branch1, branch2, branch3]
        x = torch.cat(outputs, 1)  # 在channel纬度上进行合并，1是channel的下标
        x = self.conv(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.dropout(x)
        x = self.fc2(x)
        out = torch.mul(x + y, 0.5)
        return out,timetime

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                #if m.bias is not None:
                 #   nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)

    def switch_to_deploy(self):
        self.branch1.conv2.switch_to_deploy()
        self.branch2.conv2.switch_to_deploy()
        self.branch2.conv4.switch_to_deploy()
        self.branch3.conv2.switch_to_deploy()
        self.branch3.conv4.switch_to_deploy()
        self.branch3.conv6.switch_to_deploy()

if __name__ == '__main__':
    batch_size = 32
    num_classes = 5
    input_size = 9
    hidden_size = 32
    num_layers = 2

    b1 = ParST_051(input_size=input_size, hidden_size=hidden_size,
                    num_layers=num_layers, num_classes=num_classes, init_weights=False)
    #b1.switch_to_deploy()
    summary(b1, (32,3, 9, 9),mode="eval")
    b2 = ParST_052(input_size=input_size, hidden_size=hidden_size,
                    num_layers=num_layers, num_classes=num_classes, init_weights=False)
    #b2.switch_to_deploy()
    summary(b2, (32,3, 9, 9),mode="eval")
    b3 = ParST_053(input_size=input_size, hidden_size=hidden_size,
                    num_layers=num_layers, num_classes=num_classes, init_weights=False)
    #b3.switch_to_deploy()
    summary(b3, (32,3, 9, 9),mode="eval")
    gru = ParST_054(input_size=input_size, hidden_size=hidden_size,
                    num_layers=num_layers, num_classes=num_classes, init_weights=False)
    summary(gru, (32,3, 9, 9),mode="eval")
    avg = ParST_055(input_size=input_size, hidden_size=hidden_size,
                    num_layers=num_layers, num_classes=num_classes, init_weights=False)
    summary(avg, (32, 256, 2, 2),mode="eval")
    b = ParST_050(input_size=input_size, hidden_size=hidden_size,
                   num_layers=num_layers, num_classes=num_classes, init_weights=False)
    b.switch_to_deploy()
    summary(b, (32, 3, 9, 9),mode="eval")
    print("支持的列名：", [cs.name for cs in ColumnSettings])
    for name, param in b.named_parameters():
        print(name, param.dtype)
