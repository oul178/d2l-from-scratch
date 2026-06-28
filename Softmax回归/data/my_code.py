#回归预测一个连续值
#分类预测一个离散类别

#回归是单连续数值输出，输出值介于一个自然区间R,跟真实值的区别作为损失
#分类通常是多个输出，输出i是预测为第i类的置信度

#从回归过渡到分类
#对类别进行编码，使用最简单的一位有效编码
#即，对n个类别有Y = [y1.........yn]
#yi = [0,0,0,0,0,0,...,1,......]

#使用均方误差训练
#最大值最为预测
#需要更置信的识别正确类，即对正确类的置信度远大于其它普通类
#输入特征 → 输出每个类别的概率，所有概率之和 = 1，最终选概率最大的类别作为预测结果。

#使用交叉熵来作为衡量两个概率之间的区别
#交叉熵的梯度是真实概率和预测概率的差值

#损失函数
#均方损失
#l = (y - y1)^2/2      y为真实值 y1为预测值

#绝对值损失函数
#l = |y - y1|

#结合均方损失和绝对值损失
#鲁棒损失
#l = |y-y1|-1/2  if |y - y1 |>1   #当预测值和真实值之间相差很大时使用绝对值误差
#l = (y - y1)^2/2    otherwise

import torch
from IPython import display
from d2l import torch as d2l

# ---------------------- 工具类统一放到全局顶层 ----------------------
class Accumulator:
    def __init__(self, n):
        self.data = [0.0] * n

    def add(self, *args):
        self.data = [a + float(b) for a, b in zip(self.data, args)]

    def reset(self):
        self.data = [0.0] * len(self.data)

    def __getitem__(self, idx):
        return self.data[idx]

class Animator:
    def __init__(self, xlabel=None, ylabel=None, legend=None, xlim=None,
                 ylim=None, xscale='linear', yscale='linear',
                 fmts=('-', 'm--', 'g-.', 'r:'), nrows=1, ncols=1,
                 figsize=(3.5, 2.5)):
        if legend is None:
            legend = []
        d2l.use_svg_display()
        self.fig, self.axes = d2l.plt.subplots(nrows, ncols, figsize=figsize)
        if nrows * ncols == 1:
            self.axes = [self.axes, ]
        self.config_axes = lambda: d2l.set_axes(self.axes[
            0], xlabel, ylabel, xlim, ylim, xscale, yscale, legend)
        self.X, self.Y, self.fmts = None, None, fmts

    def add(self, x, y):
        # 处理单数值y，转为列表
        if not hasattr(y, "__len__"):
            y = [y]
        n = len(y)
        # 单x复制多份匹配曲线数量
        if not hasattr(x, "__len__"):
            x = [x] * n
        # 第一次调用初始化每条曲线的xy存储列表
        if self.X is None:
            self.X = [[] for _ in range(n)]
        if self.Y is None:
            self.Y = [[] for _ in range(n)]
        # 把当前epoch的数据追加到每条曲线
        for i, (a, b) in enumerate(zip(x, y)):
            self.X[i].append(a)
            self.Y[i].append(b)
        # 清空上一轮线条
        self.axes[0].cla()
        # 循环绘制3条曲线（loss、train_acc、test_acc）
        for x_data, y_data, fmt in zip(self.X, self.Y, self.fmts):
            self.axes[0].plot(x_data, y_data, fmt)
        # 刷新坐标轴标签、图例
        self.config_axes()
        # 本地窗口实时刷新
        d2l.plt.pause(0.01)

# softmax函数
def softmax(X):
    X_exp = torch.exp(X)
    partition = X_exp.sum(1, keepdim=True)
    return X_exp / partition

# 前向网络
def net(X):
    return softmax(torch.matmul(X.reshape((-1, num_inputs)), w) + b)

# 交叉熵损失
def cross_entropy(y_hat, y):
    return -torch.log(y_hat[range(len(y_hat)), y])

# 计算单批次正确样本数量
def accuracy(y_hat, y):
    if len(y_hat.shape) > 1 and y_hat.shape[1] > 1:
        y_hat = y_hat.argmax(axis=1)
    cmp = y_hat.type(y.dtype) == y
    return float(cmp.type(y.dtype).sum())

# 测试集整体精度
def cross_accuracy(net, data_iter):
    if isinstance(net, torch.nn.Module):
        net.eval()
    metric = Accumulator(2)
    with torch.no_grad():
        for X, y in data_iter:
            metric.add(accuracy(net(X), y), y.numel())
    return metric[0] / metric[1]

# 单轮训练
def train_epoch(net, train_iter, loss , updater):
    if isinstance(net, torch.nn.Module):
        net.train()
    metric = Accumulator(3)
    for X, y in train_iter:
        y_hat = net(X)
        l = loss(y_hat, y)
        if isinstance(updater, torch.optim.Optimizer):
            updater.zero_grad()
            l.backward()
            updater.step()
            metric.add(float(l) * len(y) , accuracy(y_hat, y) , y.size().numel())
        else:
            l.sum().backward()
            updater(X.shape[0])
            metric.add(float(l.sum()), accuracy(y_hat, y) , y.numel())
    return metric[0] / metric[2] , metric[1] / metric[2]

# 完整训练流程
def train_ch3(net, train_iter, test_iter, loss, num_epochs, updater):
    # 修复ylim，必须上下限成对 [min, max]
    animator = Animator(xlabel='epoch', xlim=[1, num_epochs], ylim=[0, 2.5],
                        legend=['train loss', 'train acc', 'test acc'])
    for epoch in range(num_epochs):
        train_metrics = train_epoch(net, train_iter, loss, updater)
        test_acc = cross_accuracy(net, test_iter)
        animator.add(epoch + 1, train_metrics + (test_acc,))
    train_loss, train_acc = train_metrics
    print(f"训练完成：训练损失={train_loss:.3f}，训练精度={train_acc:.3f}，测试精度={test_acc:.3f}")
    d2l.plt.show()

# 预测可视化
def predict_ch3(net, test_iter, n=6):
    for X, y in test_iter:
        break
    trues = d2l.get_fashion_mnist_labels(y)
    preds = d2l.get_fashion_mnist_labels(net(X).argmax(axis=1))
    # 修复循环变量名冲突
    titles = [true + '\n' + pred for true, pred in zip(trues, preds)]
    d2l.show_images(X[0:n].reshape((n,28,28)),1,n,titles=titles[0:n])
    d2l.plt.show()

# ---------------------- Windows 多进程强制保护入口 ----------------------
if __name__ == '__main__':
    batch_size = 256
    # num_workers=0 关闭多进程加载，彻底规避spawn死锁
    train_iter, test_iter = d2l.load_data_fashion_mnist(batch_size)

    num_inputs = 784
    num_outputs = 10

    # 权重、偏置初始化
    w = torch.normal(0 , 0.01 , size = (num_inputs , num_outputs), requires_grad=True)
    b = torch.zeros(num_outputs , requires_grad=True)

    # 求和演示
    X = torch.tensor([[1.0,2.0,3.0],[4.0,5.0,6.0]])
    print("按列求和：", X.sum(0, keepdim=True))
    print("按行求和：", X.sum(1, keepdim=True))

    # softmax演示
    X_test = torch.normal(0,1,(2,5))
    X_prob = softmax(X_test)
    print("\nsoftmax输出：\n", X_prob)
    print("每行求和：", X_prob.sum(1))

    # 索引与交叉熵演示
    y = torch.tensor([0,2])
    y_hat = torch.tensor([[0.1,0.3,0.6],[0.3,0.2,0.5]])
    print("\n配对索引取值：", y_hat[[0,1],y])
    print("交叉熵损失：", cross_entropy(y_hat, y))
    print("样本准确率：", accuracy(y_hat, y) / len(y))

    # 训练超参
    lr = 0.1
    def updater(batch_size):
        return d2l.sgd([w,b],lr,batch_size)

    num_epochs = 10
    # 启动训练
    train_ch3(net, train_iter, test_iter, cross_entropy, num_epochs, updater)
    # 展示预测图片
    predict_ch3(net, test_iter)