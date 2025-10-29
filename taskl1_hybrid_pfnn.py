import torch
import torch.nn as nn
from HiddenLayer import HiddenLayer
from BiasLayer import BiasLayer
from PhaseInput import PhaseInput
import torch.optim as optim
from torch.optim.lr_scheduler import StepLR
from torch.utils.data import Dataset, random_split
import sys
import time
import pandas as pd
from torch.utils.tensorboard import SummaryWriter
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from sklearn.metrics import r2_score
from hilbert_phase import add_phase_column

# 上一个程序里我在融合pfnn和静态数据时使用了batchnorm但是我觉得batchnorm在训练和推理时作用
# 存在差异可能导致不稳定 所以我在这里取消batchnorm 反正事实上效果提升也是有限的
# 2024年7月14日19:07:39
# 机器 142
# 数据集 80/20固定数据集 不能随机
# 目的 训练最好的模型 并且记录pt文件用于计算测试集的pearson指标

# 超参数
batch_size_value = 32
input_shape = 11  # 举例：输入数据的形状为11-1 整体是10输入6输出的结构
output_shape = 6  # 举例：输出数据的形状为5
dropout = 0.0  # 举例：dropout率为0.5

#训练轮数
num_epochs = 160

# 正则化项系数
lambda_l2 = 0.00001
# lambda_l2 = 0.00002


# 数据集参数
train_size = 5280
test_size = 1321


device = torch.device("cuda:2" if torch.cuda.is_available() else "cpu")
# writer = SummaryWriter(log_dir='runs_0410/file_log45_0612_002',comment='log_45')
writer = SummaryWriter(log_dir='/home/public/Workspace/zzh/runs_0624/new03_hybrid_pfnn_gai_01',comment='log_45')

model_save_dir = "/home/public/Workspace/zzh/model_save_0624/"

# 加载数据 load data
# 数据处理要求
# 正常的输入 然后全过程用一个模型
# 在一个扑翼周期中标志相位
# Dataset processing
# 数据集处理
class my_dataset(Dataset):
    def __init__(self, dataset_path, use_hilbert_phase: bool = True, phase_source: str = 'yang'):
        self.dataset = pd.read_csv(dataset_path, dtype={
            'timestamp': int, 'phase': float,'f':float, 'vx': float, 'vy': float, 'vz': float,
            'sinp': float,'sinr':float, 'fx': float,'fy': float, 'fz': float, 'mx': float,'my': float,'mz': float,
            'yang': float, 'ce': float, 'Pitchcontrol': float, 'Yawcontrol': float})
        self.dataset_len = len(self.dataset)

        # 当需要时，使用 Hilbert 变换从指定列生成相位
        if use_hilbert_phase:
            source_col = phase_source if phase_source in self.dataset.columns else None
            if source_col is None:
                # 兜底：优先使用 'yang'，否则尝试 'sinp'
                for cand in ['yang', 'sinp']:
                    if cand in self.dataset.columns:
                        source_col = cand
                        break
            if source_col is not None:
                try:
                    _, _ = add_phase_column(self.dataset, source_col=source_col, out_col='phase')
                except Exception as e:
                    print(f"[WARN] Hilbert phase computation failed ({e}); keep existing 'phase' column if any.")
            else:
                print("[WARN] No suitable source column found for Hilbert phase; using existing 'phase' if present.")

    def __len__(self):
        return self.dataset_len - 1
    
        # 返回长度时减去11 避免把最后的None算成正常数据

    def __getitem__(self, index):
        f = self.dataset.loc[index]['f']
        vx = self.dataset.loc[index]['vx'] / 10
        vy = self.dataset.loc[index]['vy'] / 10
        vz = self.dataset.loc[index]['vz'] / 10
        yang = self.dataset.loc[index]['yang']
        ce = self.dataset.loc[index]['ce']
        sinp = self.dataset.loc[index]['sinp']
        sinr = self.dataset.loc[index]['sinr']
        pitch_control = self.dataset.loc[index]['Pitchcontrol']
        yaw_control = self.dataset.loc[index]['Yawcontrol']    
        phase = self.dataset.loc[index]['phase']
        data_row = [f, vx, vy, vz, yang, ce, sinp, sinr, pitch_control, yaw_control]
        # 数据升维
        feature_set_1 = [vx,vy,vz]
        feature_set_2 = [yang,ce,sinp,sinr]
        feature_set_3 = [pitch_control,yaw_control]
        feature_set_4 = [f]
        feature_set_5 = [vx,vy,vz,yang,ce,sinp,sinr,pitch_control,yaw_control]
        # 升维内容 1*2(12) 1*3(6) 2*3(8) 4*(123)(9)一共增加35维
        new_features = []
        for feature1 in feature_set_1:
            for feature2 in feature_set_2:
                new_features.append(feature1 * feature2)
        for feature1 in feature_set_1:
            for feature2 in feature_set_3:
                new_features.append(feature1 * feature2)
        for feature1 in feature_set_2:
            for feature2 in feature_set_3:
                new_features.append(feature1 * feature2)
        for feature1 in feature_set_4:
            for feature2 in feature_set_5:
                new_features.append(feature1 * feature2)
        # 将新特征添加到原始特征列表中
        data_row.extend(new_features)
        # 添加相位数据 这里相位要放在最后
        data_row.append(phase)
        
        self.data = data_row  # 就是个数组


        self.label = [self.dataset.loc[index]['fx']/8, self.dataset.loc[index]['fy']/5,
                        self.dataset.loc[index]['fz']/15,self.dataset.loc[index]['mx']/0.2,
                        self.dataset.loc[index]['my'],self.dataset.loc[index]['mz']/0.2] # 3+3 6输出
        return self.data, self.label



def trimed_dataset_split(split_percent, full_dataset):
    print("full_length")
    train_size =  int(split_percent * len(full_dataset))
    test_size = len(full_dataset) - train_size
    train_dataset, test_dataset = random_split(full_dataset, [train_size, test_size])
    # 注意划分训练集和测试集是随机的
    print("train_data_size:",len(train_dataset))
    print("test_data_size:",len(test_dataset))
    return train_dataset, test_dataset

class PhaseFunctionedNetwork(nn.Module):
    def __init__(self, input_shape, output_shape, dropout):
        super(PhaseFunctionedNetwork, self).__init__()
        self.nslices = 6
        self.layer_norm1 = nn.LayerNorm(30)
        self.layer_norm2 = nn.LayerNorm(20)

        # 定义相位生成的补充输入 phaseinput 第一维是用于插值个数nslices
        self.In = PhaseInput((self.nslices,5))

        # 激活函数选用relu
        #self.activation = nn.ELU(alpha=1.0)
        self.activation1 = nn.ReLU()
        # self.activation2 = nn.Sigmoid()


        self.W1 = HiddenLayer((self.nslices, 20, 40 ))
        self.W2 = HiddenLayer((self.nslices, output_shape, 30))


        self.b1 = BiasLayer((self.nslices, 20))
        self.b2 = BiasLayer((self.nslices, output_shape))

        # 静态权重部分    
        self.linear1 = nn.Linear(51,30)
        # self.linear2 = nn.Linear(40,10)
        # self.linear3 = nn.Linear(30,output_shape)

        print("initialization finished!")

    def forward(self, input):
        # print("enter forword process!")
        # 首先input是一个batch_size input_size的形状张量
        pscale = self.nslices * input[:,-1] #pscale形状(batch_size,1)
        # 得到的是每个input的0-6的相位标志
        pamount = pscale % 1.0
        # 对1求余得到的是0-1内的一个值 标志在这个阶段（6个阶段中的一个)处在哪个位置

        pindex_1 = pscale.to(int)
        pindex_1 = pindex_1 % self.nslices
        #pindex_1 = T.cast(pscale, 'int32') % self.nslices
        # 得到的值可能是0,1,2,3
        pindex_0 = (pindex_1-1) % self.nslices
        pindex_2 = (pindex_1+1) % self.nslices
        pindex_3 = (pindex_1+2) % self.nslices
        # 另外三个分别表示 当前阶段的前一个阶段、后一个阶段、后两个阶段
        # 比如phase*nslices得到的是3.4,那么这里pindex_1=3,即2345然后pamout=0.4

        def cubic_w(y0, y1, y2, y3, mu):
            return (
                    (-0.5 * y0 + 1.5 * y1 - 1.5 * y2 + 0.5 * y3) * mu.view(-1, 1, 1) ** 3 +
                    (y0 - 2.5 * y1 + 2.0 * y2 - 0.5 * y3) * mu.view(-1, 1, 1) ** 2 +
                    (-0.5 * y0 + 0.5 * y2) * mu.view(-1, 1, 1) +
                    y1)
            # 这里mu.view是一种广播机制 本来mu是(batchsize, 根据y的形状
        # 为了能够和y进行逐元素运算，会自动扩展mu的维度，使其与其他的数组维度匹配
        # -1 表示自动推断这一维度的大小，根据张量的总元素数量和其他维度的大小来确定。
        # 1, 1 表示将 mu 变换成两个额外的维度，第一个维度为批次大小（即 batch_size），第二个维度为 1，第三个维度也为 1。


        def cubic_b(y0, y1, y2, y3, mu):
            return (
                    (-0.5 * y0 + 1.5 * y1 - 1.5 * y2 + 0.5 * y3) * mu.view(-1, 1) ** 3 +
                    (y0 - 2.5 * y1 + 2.0 * y2 - 0.5 * y3) * mu.view(-1, 1) ** 2 +
                    (-0.5 * y0 + 0.5 * y2) * mu.view(-1, 1) +
                    y1)
        # 对bias层参数插值的维度是不一样的



        #Wamount = torch.tensor(pamount)
        Wamount = pamount.clone().detach()
        # 我希望这里Wamount是mu = torch.tensor([0.00000001, 0.2, 0.3, 0.4, 0.99999])这种类型的 这样直接送到修改后的cubic里面是可以的
        # print(Wamount.shape)
        # print(self.W0.W[pindex_2].shape)
        # 非常重要！
        # 这里pindex的维度是[32]
        # self.W0.W是nslice,20,10的形状 那么索引的就是第一个维度 nslice维度 索引对印的nslice片 得到32,20,10

        # W0 = cubic_w(self.W0.W[pindex_0], self.W0.W[pindex_1], self.W0.W[pindex_2], self.W0.W[pindex_3], Wamount)
        # 这里调用cubic来插值，y0,y1,y2,y3输入 但是插值只在y1和y2之间进行 所以pindex_1和pamout标志的就是这个阶段
        W1 = cubic_w(self.W1.W[pindex_0], self.W1.W[pindex_1], self.W1.W[pindex_2], self.W1.W[pindex_3], Wamount)
        W2 = cubic_w(self.W2.W[pindex_0], self.W2.W[pindex_1], self.W2.W[pindex_2], self.W2.W[pindex_3], Wamount)

        # bamount = torch.tensor(pamount)
        bamount = pamount.clone().detach()
        # b0 = cubic_b(self.b0.b[pindex_0], self.b0.b[pindex_1], self.b0.b[pindex_2], self.b0.b[pindex_3], bamount)
        b1 = cubic_b(self.b1.b[pindex_0], self.b1.b[pindex_1], self.b1.b[pindex_2], self.b1.b[pindex_3], bamount)
        b2 = cubic_b(self.b2.b[pindex_0], self.b2.b[pindex_1], self.b2.b[pindex_2], self.b2.b[pindex_3], bamount)



        # H0 = input[:,:-1] # 所有行 除了最后一列的所有列（去掉相位信息）
        H0 = input # 如果不去掉相位信息？

        # print(type(H0)) #<class 'torch.Tensor'>
        # print(H0.shape) #torch.Size([32, 19])
        # print(W0.shape) #torch.Size([32, 40, 19])
        # print(self.dropout0(H0.unsqueeze(2)).shape)
        # print(torch.bmm(W0, self.dropout0(H0.unsqueeze(2))).shape)
        # print(b0.shape)
        # print(H0.shape)
        

        H_origin = input[:,:10] # 这一项需要接到后面的每一层的最后 前十个特征输入不含相位

        # 从self.In_phase插值得到forward自己的In_phase
        # 利用对biase的那个插值方法
        # self.In_phase是一个[nslices,5]维度的内容
        In_phase = cubic_b(self.In.PhaseIn[pindex_0],self.In.PhaseIn[pindex_1],self.In.PhaseIn[pindex_2],self.In.PhaseIn[pindex_3],bamount)
        # 得到的一定是一个32,5维度的输入
        # cat拼接
        H0 = torch.cat((H0, In_phase), dim=1)#在第二个维度列上拼接
        # 第一个MLP 51->30
        # H1 = self.linear1(H0)
        # H1 = self.layer_norm1(H1)
        # H1 = self.activation2(H1)
        H1 = self.activation1(self.layer_norm1(self.linear1(H0)))

        H1 = torch.cat((H1,H_origin),dim=1)#拼接上原始输入

        H2 = torch.bmm(W1, H1.unsqueeze(2)).squeeze(2) + b1  # 得到20维
        H2 = self.activation1(self.layer_norm2(H2))           
        H2 = torch.cat((H2,H_origin),dim=1)#拼接上原始输入 30维

        H3 = torch.bmm(W2, H2.unsqueeze(2)).squeeze(2) + b2

        # # 第二层需要使用部分相位权重
        # H2_phase = torch.bmm(W1, H1.unsqueeze(2)).squeeze(2) + b1
        # H2_static = self.linear2(H1)
        # # 拼接
        # H2 = torch.cat((H2_phase, H2_static),dim=1)
        # H2 = self.activation1(self.layer_norm2(H2))
        # # 拼接原始向量
        # H2 = torch.cat((H2,H_origin),dim=1)

        # # 第三层 MLP
        # H3 = self.linear3(H2)

        return H3



        # H1 = self.activation((torch.bmm(W0, H0.unsqueeze(2)).squeeze(2) +b0+ self.linear1(H0)))
        # H2 = self.activation((torch.bmm(W1, H1.unsqueeze(2)) .squeeze(2) +b1+ self.linear2(H1)))
        # H3 =                 (torch.bmm(W2, H2.unsqueeze(2)) .squeeze(2) +b2+ self.linear3(H2))

        # H1 = self.layer_norm1((torch.bmm(W0, H0.unsqueeze(2)).squeeze(2) +b0+ self.linear1(H0)))
        # H1 = self.activation(H1)
        # H2 = self.layer_norm2((torch.bmm(W1, H1.unsqueeze(2)) .squeeze(2) +b1+ self.linear2(H1)))
        # H2 = self.activation(H2)
        # H3 =                 (torch.bmm(W2, H2.unsqueeze(2)) .squeeze(2) +b2+ self.linear3(H2))


        # H1 = self.activation(torch.bmm(W0, H0.unsqueeze(2)).squeeze(2) +b0) +self.activation(self.linear1(H0))
        # H1 = H1/2
        # H2 = self.activation(torch.bmm(W1, H1.unsqueeze(2)).squeeze(2) +b1)+ self.activation(self.linear2(H1))
        # H2 = H2/2
        # H3 =                 (torch.bmm(W2, H2.unsqueeze(2)) .squeeze(2) +b2+ self.linear3(H2))/2


    


"""
        # H1 = self.activation(torch.bmm(W0, self.dropout0(H0.unsqueeze(2))) + b0).squeeze(2)
        H1 = self.activation(torch.bmm(W0, H0.unsqueeze(2)).squeeze(2) +b0 +self.linear1(H0))
        H1 = self.dropout0(H1)

        # 注释这里W0 batch,output_size, input_size
        # H0.unsqueeze(2)这里是batch, input_size, 1 矩阵乘完是 batch_size, output_size, 1
        # 最后加b0 然后把 扩的最后一个维度1拿掉 squeeze
        H2 = self.activation2(torch.bmm(W1, H1.unsqueeze(2)).squeeze(2) +b1 + self.linear2(H1))
        H2 = self.dropout1(H2)
        H3 =                 torch.bmm(W2, H2.unsqueeze(2)).squeeze(2) +b2 +self.linear3(H2)

        return H3
"""
# 计算带L2正则化项的loss
# 输入 model criterion lambda_l2
def compute_loss_with_l2_regularization(model, criterion, output, target, lambda_l2):
    # 计算原始损失
    loss = criterion(output, target)
    
    # 计算L2正则化惩罚项
    l2_norm = torch.sqrt(sum(p.pow(2.0).sum() for p in model.parameters()))
    
    # 将L2正则化项添加到损失中
    loss = loss + lambda_l2 * l2_norm
    
    return loss



# train函数
# 每个epoch调用一次train函数 每个epoch会用一遍整个数据集 训练就是遍历整一遍的训练集
# 如果训练集是3977 batchsize是32那么有124次batchsize
def train(model, train_dataset, optimizer):
    running_loss = 0
    # loss_va0_total, loss_va1_total, loss_va2_total = 0, 0, 0#三个线加速度的loss_total(我感兴趣的)
    # loss_av0_total, loss_av1_total, loss_av2_total = 0, 0, 0#三个角速度loss_total(我感兴趣的)
    criterion = nn.MSELoss()

    train_loader = DataLoader(train_dataset, shuffle= True, batch_size= batch_size_value,drop_last=True)
    #last_drop表示分组完最后的凑不成batch的丢掉

    for batch_idx, data in enumerate(train_loader, 0):
        inputs, target = data
        # 这里inputs的形状是(input_shape, batch_size)
        inputs = torch.stack(inputs, dim=1)# 做过堆叠之后的形状是(batch_size, input_shape)
        target = torch.stack(target, dim=1)
        inputs = inputs.to(device, dtype=torch.float32)
        target = target.to(device, dtype=torch.float32)#float64没有必要
        optimizer.zero_grad() # 清零之前计算的梯度
        outputs = model(inputs)
        # loss = criterion(outputs, target)
        loss = compute_loss_with_l2_regularization(model, criterion, outputs, target, lambda_l2)
        # 这里的loss是包含L2正则化项的

        running_loss += loss.item()
        # 至此计算出这次batch产生的所有的loss 
        # runningloss是包含正则化惩罚项 其他的loss只是mseloss可以和之前跑的结果对比

        #调用损失值的backward()方法，计算网络参数的梯度
        loss.backward()
        #调用优化器的step()方法，更新网络参数
        optimizer.step()

        rcd_cnt = (train_size//32)//20 #相当于一个epoch记录几次

        # 3976/32=124.25
        # 每20次batch_idx输出一次runningloss
        if batch_idx % 20 == 19:#表示每20个batch输出一次平均loss 平均loss是10个batch的平均loss
            print('[%d, %5d] loss: %.4f' % (epoch + 1, batch_idx + 1, running_loss / 20))
            writer.add_scalar('Train_loss',running_loss / 20, (epoch*rcd_cnt+batch_idx/20 +1) )
            running_loss = 0.0 #每次输出伴随running_loss清零

        
# 验证集需要验证loss和r2这两个指标     
def test(model, test_dataset):
    testing_loss = 0
    testing_r2 = 0
    test_loader = DataLoader(test_dataset, shuffle=True, batch_size=batch_size_value,drop_last=True) #多余的丢掉不要
    criterion = nn.MSELoss()
    model.eval() #声明网络用于测试 关闭网络中的dropout
    for batch_idx, data in enumerate(test_loader, 0):
        inputs, target = data
        # 这里inputs的形状是(input_shape, batch_size)
        inputs = torch.stack(inputs, dim=1)# 做过堆叠之后的形状是(batch_size, input_shape)
        target = torch.stack(target, dim=1)
        inputs = inputs.to(device, dtype=torch.float32)
        target = target.to(device, dtype=torch.float32)#float64没有必要


        outputs = model(inputs)
        loss = criterion(outputs, target)
        #注意测试集的loss没有正则化项
        testing_loss += loss.item()

        target_np = target.clone().cpu().detach().numpy()
        outputs_np = outputs.clone().cpu().detach().numpy()
        r2 = r2_score(target_np, outputs_np)
        # 这里计算的是每个batch的r2 一个batch是32
        testing_r2 += r2.item()
        #1321/32=41.3
        rcd_cnt_test = test_size//32
        if batch_idx==(rcd_cnt_test-1): # batchidex30代表已经累加到31个batch的loss
            print('[test_dataset] loss: %.5f' % (testing_loss / rcd_cnt_test))
            writer.add_scalar('Test_loss',testing_loss / rcd_cnt_test,epoch) # epoch是在主函数的for循环中
            print('[test_dataset] r2: %.4f' % (testing_r2 / rcd_cnt_test))
            writer.add_scalar('Test_r2',testing_r2 / rcd_cnt_test,epoch) # epoch是在主函数的for循环中
        



timestr = time.strftime("%Y%m%d-%H%M%S")
model_save_path = model_save_dir + "hybrid_pfnn_Net_" + timestr + ".pt"






# 数据在第一次进行随机分配 分配结果用于后续各个模型的训练
# 训练集占数据集比例    
split_percent = 0.8
# 数据文件地址
#dataset_path = r"/home/public/Workspace/zzh/data_in/summarydata_log70_20240421.csv"
dataset_path = r"/home/public/Workspace/zzh/pfnn624/65_merged_data.csv"
# 读取完整的数据集 并整理数据(完整的数据集无论是分配还是训练 都需要使用)
full_dataset = my_dataset(dataset_path)
# 再读取训练和验证集的索引 实现两个数据集的完整读入


# 读取两个集合的索引
train_indices = torch.load('/home/public/Workspace/zzh/data_splited/log45_train_dataset_new_03.pth')
test_indices = torch.load('/home/public/Workspace/zzh/data_splited/log45_test_dataset_new_03.pth')
#
train_subset = Subset(full_dataset, train_indices)
test_subset = Subset(full_dataset, test_indices)

# 得到训练数据集和测试数据集
model = PhaseFunctionedNetwork(input_shape, output_shape, dropout)
model.to(device)


# scheduler = StepLR(optimizer, step_size=50, gamma=0.3)
for epoch in range(num_epochs):
    # 在100次epoch的地方先保存一次免得每次都要跑200组
    if epoch==100:
        torch.save(model.state_dict(), model_save_path)
    # if epoch < 50:
    #     l_r = 0.0008
    # elif epoch < 80:
    #     l_r = 0.0004
    # elif epoch < 110:
    #     l_r = 0.0002
    # elif epoch < 150:
    #     l_r = 0.0001
    # else:
    #     l_r = 0.00005

    if epoch < 30:
        l_r = 0.001
    elif epoch < 50:
        l_r = 0.0006
    elif epoch < 80:
        l_r = 0.0003
    elif epoch < 100:
        l_r = 0.0001
    elif epoch < 160:
        l_r = 0.00005
    else:
        l_r = 0.00005
    # if epoch < 40:
    #     l_r = 0.0008
    # elif epoch < 80:
    #     l_r = 0.0004
    # elif epoch < 80:
    #     l_r = 0.0004
    # elif epoch < 120:
    #     l_r = 0.0002
    # elif epoch < 160:
    #     l_r = 0.0001
    # else:
    #     l_r = 0.00005

    optimizer = optim.Adam(model.parameters(),lr=l_r)
    train(model, train_subset, optimizer)
    # scheduler.step()

    test(model, test_subset)




    # current_learning_rate = optimizer.param_groups[0]['lr']
    # print(f"Epoch {epoch + 1}, Learning Rate: {current_learning_rate}")

torch.save(model.state_dict(), model_save_path)
writer.close()


# 最后输出参数的维度
for name, param in model.named_parameters():
    print(f"Parameter name: {name}, Size: {param.size()}")


"""
[test_dataset] loss: 0.00764
[test_dataset] r2: 0.7890
Parameter name: layer_norm1.weight, Size: torch.Size([30])
Parameter name: layer_norm1.bias, Size: torch.Size([30])
Parameter name: layer_norm2.weight, Size: torch.Size([20])
Parameter name: layer_norm2.bias, Size: torch.Size([20])
Parameter name: In.PhaseIn, Size: torch.Size([6, 5])
Parameter name: W1.W, Size: torch.Size([6, 10, 40])
Parameter name: b1.b, Size: torch.Size([6, 10])
Parameter name: linear1.weight, Size: torch.Size([30, 51])
Parameter name: linear1.bias, Size: torch.Size([30])
Parameter name: linear2.weight, Size: torch.Size([10, 40])
Parameter name: linear2.bias, Size: torch.Size([10])
Parameter name: linear3.weight, Size: torch.Size([6, 30])
Parameter name: linear3.bias, Size: torch.Size([6])
"""
