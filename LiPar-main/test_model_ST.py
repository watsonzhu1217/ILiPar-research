from torch import nn
import torch
import time
import numpy as np
from torchinfo import summary
from collections import OrderedDict

class ConvBN(nn.Sequential):
    def __init__(self, in_channel, out_channel, kernel_size=3, stride=1, groups=1):
        # group如果等于输入特征模型的深度，则为DW卷积
        padding = (kernel_size - 1) // 2
        super(ConvBN, self).__init__(
            nn.Conv2d(in_channel, out_channel, kernel_size, stride, padding, groups=groups, bias=False),
            nn.BatchNorm2d(out_channel)
        )
class ConvBNReLU(nn.Sequential):
    def __init__(self, in_channel, out_channel, kernel_size=3, stride=1, groups=1):
        # group如果等于输入特征模型的深度，则为DW卷积
        padding = (kernel_size - 1) // 2
        super(ConvBNReLU, self).__init__(
            nn.Conv2d(in_channel, out_channel, kernel_size, stride, padding, groups=groups, bias=False),
            nn.BatchNorm2d(out_channel),
            nn.ReLU6(inplace=True)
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
            print("chong ",inputs.shape)
            print("chong ", self.rbr_reparam.kernel_size, self.rbr_reparam.stride, self.rbr_reparam.padding)
            print("chong ",self.rbr_reparam(inputs).shape)
            return self.nonlinearity(self.rbr_reparam(inputs))

        if self.rbr_identity is None:
            id_out = 0
        else:
            id_out = self.rbr_identity(inputs)

        print("3x3",self.rbr_dense(inputs).shape)
        print("1x1",self.rbr_1x1(inputs).shape)
        print("id", id_out)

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

class ParDW(nn.Module):
    def __init__(self, input_size,hidden_size,num_layers,num_classes=1000, init_weights=False):
        super(ParDW, self).__init__()
        self.input_size=input_size
        self.hidden_size=hidden_size
        self.num_layers=num_layers
        self.gru=nn.GRU(input_size,hidden_size,num_layers,batch_first=True)
        self.fc1=nn.Linear(hidden_size,num_classes)

        self.branch1 = nn.Sequential(OrderedDict(
            conv1=ConvBNReLU(3, 64, kernel_size=1),
            #conv1=CBRblock(3, 64, kernel_size=1),
            conv2=CBRblock(64, 64, stride=8,padding=1, groups=64)
        )
        )
        self.branch2 = nn.Sequential(OrderedDict(
            conv1 = ConvBNReLU(3, 128, kernel_size=1),
            conv2 =CBRblock(128, 128, stride=4,padding=1, groups=128),
            conv3 =ConvBN(128, 256, kernel_size=1),
            conv4 =CBRblock(256, 256, stride=2,padding=1, groups=256)
        )
        )
        self.branch3 = nn.Sequential(OrderedDict(
            conv1 =ConvBNReLU(3, 32, kernel_size=1),
            conv2 =CBRblock(32, 32, stride=2,padding=1, groups=32),
            conv3 =ConvBN(32, 96, kernel_size=1),
            conv4 =CBRblock(96, 96, stride=2,padding=1, groups=96),
            conv5 =ConvBN(96, 192, kernel_size=1),
            conv6 =CBRblock(192, 192, stride=2,padding=1, groups=192)
        )
        )
        '''
        self.branch1 = nn.Sequential(
            ConvBNReLU(3, 64, kernel_size=1),
            ConvBNReLU(64, 64, stride=8, groups=64)
        )
        self.branch2 = nn.Sequential(
            ConvBNReLU(3, 128, kernel_size=1),
            ConvBNReLU(128, 128, stride=4, groups=128),
            ConvBN(128, 256, kernel_size=1),
            ConvBNReLU(256, 256, stride=2, groups=256)
        )

        self.branch3 = nn.Sequential(
            ConvBNReLU(3, 32, kernel_size=1),
            ConvBNReLU(32, 32,
                       stride=2, groups=32),
            ConvBN(32, 96, kernel_size=1),
            ConvBNReLU(96, 96, stride=2, groups=96),
            ConvBN(96, 192, kernel_size=1),
            ConvBNReLU(192, 192, stride=2, groups=192)
        )'''

        self.conv = ConvBN(512, 64)
        #self.conv = ConvBN(64, 64)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.dropout = nn.Dropout(0.5)
        self.fc2 = nn.Linear(64, num_classes)
        #self.fc = nn.Linear(64, num_classes)
        if init_weights:
            self._initialize_weights()

    def forward(self, x):
        device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        y=x.reshape(-1,27,self.input_size)
        h0=torch.zeros(self.num_layers,y.size(0),self.hidden_size)
        y,_=self.gru(y,h0)
        y=self.fc1(y[:,-1,:])

        branch1 = self.branch1(x)
        branch2 = self.branch2(x)
        branch3 = self.branch3(x)

        outputs = [branch1, branch2, branch3]
        x = torch.cat(outputs, 1)  # 在channel纬度上进行合并，1是channel的下标
        #x=branch1
        print("x",x.shape)
        x = self.conv(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.dropout(x)
        x = self.fc2(x)

        out=torch.mul(x+y,0.5)
        return out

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

def main():
    num_classes = 5
    input_size = 9
    hidden_size = 32
    num_layers = 2

    f1 = torch.randn(32, 3, 9, 9)
    block = ParDW(input_size=input_size,hidden_size=hidden_size,
                  num_layers=num_layers,num_classes=num_classes, init_weights=True)
    #print(f1)
    #summary(block)
    block.eval()
    with torch.no_grad():
        #summary(block)
        output1 = block(f1)
        #print(output1)
        print("out1",output1.size())
        #print(block.branch1.conv1.conv.weight)
        #print(block.branch1.conv1.conv.weight.shape)


        start_time = time.time()
        for _ in range(100):
            block(f1)
        print(f"consume time: {time.time() - start_time}")

        # re-parameterization
        #block.branch1.conv1.switch_to_deploy()
        block.switch_to_deploy()
        #summary(block)
        output2 = block(f1)
        print("out2", output1.size())

        start_time = time.time()
        for _ in range(100):
            block(f1)
        print(f"consume time: {time.time() - start_time}")


        np.testing.assert_allclose(output1.numpy(), output2.numpy(), rtol=1e-03, atol=1e-05)
        print("convert module has been tested, and the result looks good!")


if __name__ == '__main__':
    main()