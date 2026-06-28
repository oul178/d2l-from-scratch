import torch
import d2l
print("PyTorch版本：", torch.__version__)
print("GPU是否可用：", torch.cuda.is_available())
# 测试d2l库是否正常加载
print("d2l库版本：", d2l.__version__)