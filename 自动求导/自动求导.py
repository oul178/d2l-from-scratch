#假设我们想对函数 y =2X(转置)*X求导

import torch

x = torch.arange(4.0)

x.requires_grad = True#说明需要梯度，梯度存储在X.grad

y =2 * torch.dot(x, x)#y等于x和x的内积成2

y.backward()#通过反向传播计算y关于x每一个分量的梯度

print(x.grad)

print(x.grad == 4*x)

#在默认情况下torch会默认累计梯度

x.grad.zero_()#梯度清零

y = x.sum()

y.backward()

print(x.grad)

#将一些计算挪到计算图之外

x.grad.zero_()

y = x*x

u = y.detach()#将y视为一个常数而非关于x的函数，这用于需要将一些网络参数固定时使用

z = u * x

z.sum().backward()#由于u是一个常数此时z关于x的梯度就是u

print(x.grad == u)

x.grad.zero_()

y.sum().backward()

print(x.grad == 2 * x)#此时y仍热是x的函数可以求梯度

def f(a):

    b = 2 * a

    while b.norm() < 1000:

        b *= 2

        if b.sum() > 0:

            c = b

        else:

            c = 100 * b

        return c

a = torch.randn(size = (), requires_grad = True)

d = f(a)

d.backward()#反向传递隐式构造在处理函数控制流时依旧有效

print(a.grad == d / a)

