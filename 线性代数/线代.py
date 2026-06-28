import torch

#标量
x = torch.tensor([3.0])

y = torch.tensor([4.0])

# 向量

x = torch.arange(4)#可以将向量理解为多个标量的列表
print(len(x))
print(x.shape)

# 矩阵
A = torch.arange(20).reshape(5 , 4)
print(A)
print(A.shape)
print(A.T)#矩阵转置

# 对称矩阵
B = torch.tensor([[1,2,3],[2,0,4],[3,4,5]])
print(B==B.T)

#多维数据结构
x = torch.arange(24).reshape(2, 3, 4)#可知，第二位(3)是行，第三位（4）是列，第一位2是矩阵个数
print(x)

#给定具有相同形状的任何两个张量，任何按元素二元运算的结果都将是相同形状的张量
A = torch.arange(20).reshape(5,4)
B = A.clone()
print(A)
print(B+A)
print(A*B)#哈达玛 积两个向量的对应元素相称

print(A.sum())#所有元素之和

A_sum_axis0 = A.sum(axis = 0)
print(A_sum_axis0)
print(A_sum_axis0.shape)

A_sum_axis1 = A.sum(axis = 1)
print(A_sum_axis1)
print(A_sum_axis1.shape)

# # print(A.mean(axis = 0))
# print(A.sum(axis = 0))

sum_A = A.sum(axis = 0,keepdim=True)#在按指定维度求和时会默认丢掉这个维度，keepdim=True表示保留维度
print(sum_A)

A_cumsum=A.cumsum(axis = 0)
print(A_cumsum)

X = torch.tensor([0,1,2,3])

Y = torch.ones(4)

# print(torch.dot(X,Y))#表示点积
#矩阵乘向量
# print(A.shape)
#
# print(torch.mv(A,X))

#矩阵相乘
# B = torch.ones(4,3)
#
# print(torch.mm(A,B))

#范数
u = torch.tensor([3.0,-4.0])

print(torch.norm(u))#等于所有元素平方和再开方（L1范数）

print(torch.abs(u).sum)#等于所有元素绝对值之和（L2范数）


print(torch.norm(torch.ones((4,9))))#f范数等于矩阵各元素平方和再开方

