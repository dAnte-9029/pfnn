import numpy as np
import torch
import torch.nn as nn
import torch.nn.init as init

# 我看起来HiddenLayer就是一个三维数组 和层没有什么关系
# 所以这里的bias层 也就是一个二维数组 第一维是nslices 第二维是神经元个数



class BiasLayer(nn.Module):
    def __init__(self, weights_shape):
        super(BiasLayer, self).__init__()
        self.b = nn.Parameter(torch.Tensor(*weights_shape))
        init.xavier_uniform_(self.b)

    def forward(self, x):
        pass

# 创建BiasLayer实例
weights_shape = (4, 10)
# 注意这里的第一个维度是因为pfnn有一个nslices 和batch没有关系
bias_layer = BiasLayer(weights_shape)
# print(bias_layer.b)
# print("its biaslayer.py")