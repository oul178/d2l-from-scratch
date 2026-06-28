
import torch
import torchvision#pytorch对计算机视觉识别的库
from IPython.core.pylabtools import figsize
from torch.utils import data
from torchvision import transforms#对数据进行操作
from d2l import torch as d2l

from 线性回归.线性回归 import batch_size

d2l.use_svg_display()#使用svg来显示图片

#通过ToTensor将图像数据从PIL类型转变为32位浮点类型
#并除以255使得所有像素值均在0-1之间
trans = transforms.ToTensor()#将图片转为pytorch的tensor
#使用框架自带的函数FashionMNIST函数来下载和读取图片数据到内存中
mnist_train = torchvision.datasets.FashionMNIST(root='../data', train=True, transform=trans, download=True)
# train=True：意思是读取训练数据集
# transform=trans：意思是将图片转为tensor而不是原本的图片
# download=True：默认从网上下载

# 与上述基本相同，train=False意思是测试数据集
mnist_test = torchvision.datasets.FashionMNIST(root='../data', train=False, transform=trans , download=True)
# 输出训练数据集和测试数据集的长度
print(len(mnist_train))#六万张图片
print(len(mnist_test))#一万张图片
# mnist_train[0][0]:两个下标，第一个下标表示第几个样例，第二个下标表示第几个图片
# mnist_train[22][3]：表示第23样例的第四张图片
print(mnist_train[0][0].shape)#第一张图片的形状

#定义两个函数来画出数据集
def get_fashion_mnist_labels(labels):
    """返回Fashion-MNIST数据集的文本标签"""
    text_labels = ['t-shirt' , 'trouser' , ' pullover' , 'dress' , 'coat', 'sandal',
                   'shorts' , 'sneaker' , 'bag' , 'ankle boot']
    return [text_labels[int (i)] for i in labels]

def show_images(imgs , num_rows , num_cols , titles = None , scale = 1.5):
    """plot a list of images"""
    figsize = (num_cols * scale, num_rows * scale)
    _ , axes = d2l.plt.subplots(num_rows , num_cols , figsize=figsize)
    axes = axes.flatten()
    for i, (ax , img) in enumerate(zip(axes , imgs)):
        if torch.is_tensor(img):
            ax.imshow(img.numpy(), cmap='gray')
        else:
            ax.imshow(img)
        if titles:
            ax.set_title(titles[i])
        d2l.plt.show()
x ,y =next(iter(data.DataLoader(mnist_train,batch_size=18)))

show_images(x.reshape(18,28,28),2,9,titles=get_fashion_mnist_labels(mnist_train.targets))

batch_size = 256

def get_dataloader_workers():
    """使用四个进程来读取的数据"""
    return 0

train_iter = data.DataLoader(mnist_train , batch_size=batch_size, shuffle=True, num_workers=get_dataloader_workers())
#num_workers就是需要的进程数，mnist_train是提前定义好的对象数据集，shuffle=True：需要打乱数据
timer = d2l.Timer()
for x,y in train_iter:
    continue
f'{timer.stop():.2f} sec'