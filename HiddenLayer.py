import numpy as np
import torch
import torch.nn as nn
import torch.nn.init as init
# 我看起来HiddenLayer就是一个三维数组 和层没有什么关系


class HiddenLayer(nn.Module):

    def __init__(self, weights_shape):
        super(HiddenLayer, self).__init__()
        self.W = nn.Parameter(torch.Tensor(*weights_shape))
        init.xavier_uniform_(self.W)
        # 初始化给一些数值

    def forward(self, x):
        pass

# 创建HiddenLayer实例


weights_shape = (4, 2, 3)
hidden_layer = HiddenLayer(weights_shape)
# print(hidden_layer.W)
