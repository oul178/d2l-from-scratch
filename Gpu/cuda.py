import torch
a = torch.ones((3,1))

a = a.cuda(0)
b = torch.ones((3,1)).cuda(0)
print(a+b)