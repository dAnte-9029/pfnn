import numpy as np
import torch
import torch.nn as nn
import torch.nn.init as init
# 我看起来HiddenLayer就是一个三维数组 和层没有什么关系


class PhaseInput(nn.Module):

    def __init__(self, weights_shape):
        super(PhaseInput, self).__init__()
        self.PhaseIn = nn.Parameter(torch.Tensor(*weights_shape))
        init.xavier_uniform_(self.PhaseIn)
        # 初始化给一些数值

    def forward(self, x):
        pass

# 创建HiddenLayer实例


# weights_shape = (6, 5)
# length = 5
# phase_input = PhaseInput(weights_shape)
# print(phase_input.PhaseIn)
