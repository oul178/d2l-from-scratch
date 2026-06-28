import torch

# x = torch.arange(12)#x是一个0到11的向量

# print(x)

# print(x.shape)

# print(x.numel())#元素的个数

# x = x.reshape(3, 4)#在不改变x向量数量的情况下修改向量形状变为一个三行四列的矩阵？

# print(x)

# print(torch.zeros(2 , 3 , 4))#三乘四的矩阵有两个

# print(torch.tensor([[1,23,4,5],[1,2,3,4],[1,2,3,4]]))#用一个列表嵌套

# x = torch.tensor([1.0, 2, 4,8])

# y = torch.tensor([2, 2, 2, 2])

# print(x+y)
# print(x-y)
# print(x*y)
# print(x/y)
# print(x**y)#幂运算对每一个x元素求y的对应元素次方

# print(torch.exp(x))#指数运算

x = torch.arange(12,dtype=torch.float32).reshape(3,4)

y = torch.tensor([[2.0,1,4,3],[1,2,3,4],[4,3,2,1]])

print(torch.cat((x,y),dim=0))#dim=0表示再行上合并

print(torch.cat((x,y),dim=1))#dim=1表示再y轴合并

print(x.sum())

a = torch.arange(3).reshape(3,1)
b = torch.arange(2).reshape(1,2)
print(a)
print(b)
print(a+b)#两个维度相同（都是二维），但形状不同向量的加法机制，回将a的列补齐为2（因为b的列大于a且为2），同理将b的行补齐为3

print(x[-1])#最后一行
print(x[1:3])#左开右闭区间

x[1,2]= 9#写入
x[0:2,:] = 12#整体写入将第0，1行全部列修改为12
print(x)

before = id(y)#相当于将y的指针（内存地址），存于before
y = x+y#由于这一步运算导致y的内存地址改变
print(before==y)

#执行原地操作
z = torch.zeros_like(y)
print("z:id",id(z))
z = x+y#由于z自己并未参与运算，只是将运算结果存于z所以z的存储地址不会变
print("z:id",id(z))

A = x.numpy()
B = torch.tensor(A)
print(type(A))
print(type(B))

