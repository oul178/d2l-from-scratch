#实例背景：竞价买房

# 假设 1：影响房价的关键因素是卧室个数，卫生间个数，和居住面积，记为 (x_1,x_2,x_3)

# 假设 2：成交价是关键因素的加权和

# (y = w_1x_1 + w_2x_2 + w_3x_3 + b)

# 权重和偏差的实际值在后面决定

# 线性模型可以看作一个单层的神经网络（因为带权重的层只有一个）

# 比较真实值和预估值，例如房屋售价和估价

# 假设 y 是真实值，y1 是估计值，我们可以比较

# l = (y-y1)^2/2

# 这个叫做平方损失

# 收集一些数据点来决定参数值（权重和偏差），例如过去 6 个月卖的房子

# 这被称之为训练数据

# 通常越多越好

# 假设我们有 n 个样本，记

# X = [x1......xn]     Y = [y1...........yn]

# 通过对n个数据，依次进行平方损失计算再求均值来衡量训练损失

# 从而不断优化参数w和b，使得训练损失最小

# 挑选一个初始值 w0

# 重复迭代参数 (t=1,2,3.....n)

# wt = wt-1 - 𝜂(dl/dwt-1)

# #损失函数对上一代权重wt-1的梯度，直观表示就是(dl/dwt-1)就是点wt-1关于l上升最快的方向

# 𝜂学习率

# 沿梯度方向将增加损失函数值

# 学习率：步长的超参数

# 学习率的选择不能太大也不能太小

# 太大会导致wt不断反复横跳不能做到真正的迭代减少

# 太小会导致梯度计算次数过多，消耗硬件和时间成本

# 在整个训练集上算梯度太贵

# 一个深度神经网络可能需要数小时的计算

# 我们可以随机采用一批b个样本 i1.........ib

# b是批量大小，另一个重要的超参数（目前已知的另一个超参数是学习率），（超参数：人为提前定义好的参数）

import matplotlib.pyplot as plt

import random

#随机梯度下降

import torch

from d2l import torch as d2l



def synthetic_data(w ,b ,num_examples):
    """用于生产 y = wx + b + 噪声
        w = [2,-3.4]
        b = [4.2]
    """
    x = torch.normal(0 , 1 , (num_examples , len(w))) #x是均值为0，方差为1,num_examples个样本，长度为w
    y = torch.matmul(x, w) + b#matmul是矩阵乘法的意思
    y += torch.normal(0 , 0.01 , y.shape) #加入均值为0，方差为0.01的噪声
    return x ,y.reshape((-1,1))#做成列向量返回，方便计算

true_w = torch.tensor([2,-3.4])
true_b = 4.2
features,labels = synthetic_data(true_w,true_b,1000)#生成1000 条带噪声的线性回归模拟数据，并把返回的两个结果分别赋值给变量 features（特征）、labels（标签 / 真实 y 值）。
                                                                 # 这里features对应x是一个两列1000行的矩阵，lables对应y是一个1000行的列向量
print('features:',features[0])
print('labels:',labels[0])
d2l.set_figsize()#设置画布大小
d2l.plt.scatter(features[:,1].detach().numpy() ,  labels.detach().numpy(),1 )
plt.show()

#批量数据采集：每次返回一小批数据，实现 SGD 小批量采样
def data_iter(batch_size, features, labels):
    num_examples = len(features)
    indices = list(range(num_examples))#生成 0~999 所有样本下标，将其存放在一个列表中
    random.shuffle(indices)#将所有index打乱使得无序
    for i in range(0, num_examples, batch_size):
        batch_indices = indices[i:min(i + batch_size, num_examples)]#将需要选择到的数据每隔batch_size个进行选取
        yield features[batch_indices], labels[batch_indices]#yield相当于一个需要重复执行的return操作，每一次都return一直到循环结束

batch_size = 10

for x,y in data_iter(batch_size, features, labels):
    print(x)
    print(y)
    break

#d定义初始化参数
w = torch.normal(0 , 0.01 , size=(2,1),requires_grad=True)
b = torch.zeros(1,requires_grad=True)

#定义线性回归模型
def linreg(x,w,b):
    """线性回归模型"""
    return torch.matmul(x,w) + b

#定义损失函数
def squared_loss(y_hat,y):
    return (y_hat-y.reshape(y_hat.shape))**2/2

#定义优化算法
def sgd(params,lr ,batch_size):
    with torch.no_grad():
        for param  in params:
            param -= lr * param.grad / batch_size
            param.grad.zero_()

#训练过程
if __name__ == '__main__':
    lr = 0.03
    num_epochs = 3#完整遍历全部 1000 条数据3 遍，每完整遍历一遍叫 1 个 epoch
    net = linreg#简化函数，取别名
    loss = squared_loss#简化函数，取别名

    for epoch in range(num_epochs):
        for x,y in data_iter(batch_size, features, labels):
            l = loss(net(x,w,b),y)#前向传播，计算当前批次每个样本损失
            l.sum().backward()
            sgd([w,b],lr,batch_size)#使用参数的梯度更新参数w,b
        with torch.no_grad():#关闭梯度计算
            train_l = loss(net(features,w,b),labels)
            print(f"epoch {epoch} loss {train_l}")

print(f"w的误差值{true_w - w.reshape(true_w.shape)}")
print(f'b的误差值{true_b - b}')