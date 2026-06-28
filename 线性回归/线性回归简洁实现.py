import numpy as np
import torch
from torch.utils import data
from d2l import torch as d2l
from torch import nn

true_w = torch.tensor([2 , -3.4])
true_b = 4.2

features, labels  =  d2l.synthetic_data(true_w,true_b,1000)#使用d2l的内置函数来获取训练集

def load_array(data_array,batch_size,is_train):#data_array：元组，本例传入(features, labels)，存放特征张量和标签张量
    """构造一个pytorch数据迭代器"""
    dataset = data.TensorDataset(*data_array)#*data_array解包操作
    return data.DataLoader(dataset, batch_size, shuffle=True)

batch_size = 10
data_iter = load_array((features,labels),batch_size,True)#取一批数据
print(next(iter(data_iter)))#把加载器转为迭代器

#使用框架预定义好的层
net = nn.Sequential(nn.Linear(2, 1))#表示输入两个值x1x2，输出一个值y

net[0].weight.data.normal_(0 , 0.01)#取出神经网络的第零层的w,即初始化w

net[0].bias.data.fill_(0)#取出神经网络的第零层的b,即初始化b
#使用均方误差
loss = nn.MSELoss()
#实例化SGD优化参数方式
trainer = torch.optim.SGD(net.parameters(), lr=0.03)#net.parameters()获取训练所需参数(w,b)

if __name__ == '__main__':

    num_epochs = 3
    for epoch in range(num_epochs):
        for x, y in data_iter:#x,y是循环临时解包变量，data_iter中存放的数据结构为([1,2],[1])
            l = loss(net(x),y)#前向传播，输入批次特征 x，得到模型预测值y1
            trainer.zero_grad()#默认梯度会累加，每一批计算前必须清空上一批残留梯度，否则梯度叠加更新出错
            l.backward()
            trainer.step()
        l = loss(net(features),labels)
        print(f'epoch:{epoch} loss:{l}')

