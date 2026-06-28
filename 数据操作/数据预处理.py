#假如有一个原始数据，将数据读取进来，使得通过机器学习的方法处理数据
#创建一个人工数据集，存在一个csv文件中

import os
import pandas as pd
import torch
os.makedirs(os.path.join('..','data'),exist_ok=True)#'..'当前程序运行的工作目录的上一级目录
data_file = os.path.join('..','data','house_tiny.csv')#csv每一行是一个数据，每一个域是分开的
with open(data_file,'w') as f:
    f.write('NumRooms,Alley,Price\n')  # 列名
    f.write('NA,Pave,127500\n')  # 每行表示一个数据样本
    f.write('2,NA,106000\n')    #NA表示位置数据
    f.write('4,NA,178100\n')
    f.write('NA,NA,140000\n')

data = pd.read_csv(data_file)
print(data)

#将文件中缺失的数据补全
inputs, outputs = data.iloc[:, 0:2], data.iloc[:, 2]
inputs = pd.get_dummies(inputs, dummy_na=True)#把文字类别转换成 0/1 数值，方便模型计算
inputs = inputs.fillna(inputs.mean())
# 对分类列Alley做独热编码，自动填充缺失值

print("\n处理完分类缺失后的完整特征：")
print(inputs)
X, y = torch.tensor(inputs.values), torch.tensor(outputs.values)

