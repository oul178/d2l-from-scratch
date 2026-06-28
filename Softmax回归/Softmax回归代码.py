#从零开始实现
from d2l import torch as d2l
import torch
from IPython import display

from Softmax回归.data.my_code import Accumulator

#实现softmax
def softmax(x):#这里的x，是原始输出 O = xw+b
    x_exp = torch.exp(x)# 对矩阵x中的元素都求指数
    partition = x_exp.sum(1,keepdim=True)#按行求和
    # 当两个张量做四则运算（+ - * /）时，若维度不相同，PyTorch
    # 会自动复制扩展张量，让两者维度对齐后再计算
    # x_exp.shape = [256,1] partition.shape = [256,1]
    # x_exp / partition时会将partition扩展为[256 , 10](每一行都是10个相同的数，数值为x_exp的行和)
    return x_exp / partition #维度匹配广播机制

#验证上述代码


#实现softmax回归模型
def net(x):
    # x.reshape(-1 ,w.shape[0]) = x.reshape(256, 784) = 将x压缩从28*28的图片到1*784的向量
    return softmax(torch.matmul(x.reshape(-1,w.shape[0]),w )+ b)



def cross_entropy_loss(y_hat, y):
    return -torch.log(y_hat[range(len(y_hat)),y])



def accuracy(y_hat, y):
    if len(y_hat.shape) >1 and y_hat.shape[0] >1:
        y_hat = y_hat.argmax(dim=1)# 按行找每行最大值对应的下标 y_hat = [2,2]
    cmp = y_hat.type(y.dtype) == y# 将y_hat和y都转化为相同形状 cmp = tensor([False,True]) = ([0,1])
    return float(cmp.type(y.dtype).sum())# 将cmp布尔向量中的True =1 的个数相加



def evaluate_accuracy(net , data_iter,device):
    """计算在指定数据集上的模型精度"""
    if isinstance(net, torch.nn.Module):
        net.eval()#如果模型是一个使用torch.nn的模型,将模型设置为评估模式
    metric = Accumulator(2)# Accumulator(2)：累加器，维护两个数值：[正确总数, 样本总数量]

    for X, y in data_iter:#取出一批数据和对应x的真实类别y
        # net(X)的输出是原始输出o，即：wX+b的输出
        # metric.add(a, b)累加器执行 metric[0] += a，metric[1] += b
        # 即：metric[0] += 预测正确数量 metric[1] += 样本总数
        X, y = X.to(device), y.to(device)
        metric.add(accuracy(net(X), y), y.numel())# y.numel()是样本总数
    return metric[0] / metric[1]#分类正确的样本数/总样本数

class Accumulator:# 用来批量累加多组数值
    def __init__(self, n):# 参数 n：需要同时维护几个累加变量
        self.data = [0.0] * n # self.data：存储累加数值的列表，初始全是 0.0 浮点型
    # 样例：
    #metric = Accumulator(2)
    # self.data = [0.0, 0.0]
    # metric[0] 存正确数量，metric[1] 存总样本数

    def add(self, *args):# *args：可变参数，可以一次性传入多个要累加的值
        # zip(self.data, args)：把原有累加值和新传入的值两两配对
        self.data = [a + float(b) for a, b in zip(self.data, args)]
        # 样例
        # metric = Accumulator(2)
        # 第一批：正确1个，样本2个
        # metric.add(1, 2)
        # zip([0,0], (1,2)) → (0+1, 0+2) → data=[1.0, 2.0]

        # 第二批：正确3个，样本4个
        # metric.add(3, 4)
        # zip([1,2], (3,4)) → (1+3, 2+4) → data=[4.0, 6.0]

    def reset(self):# 把所有累加值重置回 0，适合一轮 epoch 结束后重新统计下一轮数据。
        self.data = [0.0] * len(self.data)

    def __getitem__(self, idx):
        # 重写这个方法后，可以直接用
        # metric[0]、metric[1]
        # 取值，不用写
        # metric.data[0]
        return self.data[idx]

def train_epoch_ch3(net ,train_iter,loss,updater,device ):
    if isinstance(net, torch.nn.Module):
        net.train()
    metric = Accumulator(3)# 维护三个累加变量
    for X, y in train_iter:
        X, y = X.to(device), y.to(device)
        y_hat = net(X)# y_hat是softmax(O)得出的256*10的矩阵每一行是一张图片对应的各类概率
        l = cross_entropy_loss(y_hat,y)
        if isinstance(updater, torch.optim.Optimizer):
            updater.zero_grad()
            l.backward()
            updater.step()# 更新参数
            metric.add(float(l) * len(y) , accuracy(y_hat, y),
                       y.size().numel())
        else:
            l.sum().backward()
            updater(X.shape[0])
            metric.add(float(l.sum()) , accuracy(y_hat, y) , y.numel())
    return metric[0] / metric[2] , metric[1] / metric[2]#metric[0]是所有样本的损失,metric[1]是正确分类的个数,metric[2]是样本总数

class Animator:
    def __init__(self, xlabel=None, ylabel=None, legend=None, xlim=None, ylim=None,
                 xscale='linear', yscale='linear', fmts=('-','m--','g-.','r:'),
                 nrows=1, ncols=1,figsize=(3.5,2.5)):
        if legend is None:
            legend = []
        d2l.use_svg_display()
        self.fig,self.axes = d2l.plt.subplots(nrows, ncols, figsize=figsize)
        if nrows *ncols == 1:
            self.axes = [self.axes,]
        self.config_axes = lambda: d2l.set_axes(self.axes[0],xlabel,ylabel,xlim,ylim,xscale,yscale,legend)
        self.X, self.Y, self.fmts = None, None, fmts

    def add(self, x, y):
        # 把单个数字转列表
        if not hasattr(y, '__len__'):
            y = [y]
        n = len(y)
        # 第一次调用，初始化X、Y容器
        if self.X is None:
            self.X = [[] for _ in range(n)]
            self.Y = [[] for _ in range(n)]
        # 每条曲线分别追加x、y
        for i, xi, yi in zip(range(n), [x] * n, y):
            self.X[i].append(xi)
            self.Y[i].append(yi)
        # 清空原图，重新绘制所有曲线
        self.axes[0].cla()
        for i in range(n):
            self.axes[0].plot(self.X[i], self.Y[i], self.fmts[i])
        # 配置坐标轴、图例
        self.config_axes()
        # 显示图像
        d2l.plt.draw()

def train_ch3(net ,train_iter,test_iter,loss,num_epochs,updater,device):
    animator = Animator(
        xlabel='epoch',
        xlim=[1,num_epochs],
        ylim=[0.3,0.9],
        legend=['train loss','train acc','test acc']
    )
    for epoch in range(num_epochs):
        train_metrics = train_epoch_ch3(net, train_iter, loss, updater, device)
        test_acc = evaluate_accuracy(net, test_iter, device)
        train_loss, train_acc = train_metrics
        # 一次性传入3个指标，对应3个图例
        animator.add(epoch + 1, [train_loss, train_acc, test_acc])
    # 训练完成，强制弹出图像窗口
    d2l.plt.show()


def updater(batch_size):
    return  d2l.sgd([w,b],lr,batch_size)



if __name__ == '__main__':
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    batch_size = 2048
    train_iter, test_iter = d2l.load_data_fashion_mnist(batch_size)
    num_inputs = 784
    num_outputs = 10
    w = torch.normal(0, 0.01, size=(num_inputs, num_outputs), requires_grad=True, device=device)
    b = torch.zeros(num_outputs, requires_grad=True , device=device)
    lr = 0.1
    def updater(batch_size):
        return d2l.sgd([w, b], lr, batch_size)
    num_epochs = 10
    # 训练放在主函数内
    train_ch3(net, train_iter, test_iter, cross_entropy_loss, num_epochs, updater,device)
    e = evaluate_accuracy(net, test_iter,device)
    print("测试集准确率：", e)