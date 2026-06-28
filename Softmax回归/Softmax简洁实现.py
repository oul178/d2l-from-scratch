import torch
from torch import nn
from d2l import torch as d2l

batch_size = 256
train_iter, test_iter = d2l.load_data_fashion_mnist(batch_size)# 生成训练数据和测试数据集

#torch不会隐式的调整输入形状
#因此需要定义展平层Flatten()来将
net = nn.Sequential(nn.Flatten(),nn.Linear(784,10))

def init_weights(m):
    if type(m) == nn.Linear:# 判断当前是否为全连接层
        nn.init.normal_(m.weight, std=0.01)

# net 是的神经网络模型（nn.Sequential / 自定义nn.Module）
net.apply(init_weights)# 递归遍历模型所有子层 每一层实例作为参数传入 init_weights

loss = nn.CrossEntropyLoss()

trainer = torch.optim.SGD(net.parameters(), lr=0.1)

num_epochs = 10

d2l.train_ch6(net, train_iter, test_iter,  num_epochs,lr=0.1 ,device=torch.device('cpu'))



