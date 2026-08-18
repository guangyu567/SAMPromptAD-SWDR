from .model import *

# def get_model_from_args(**kwargs)->WinClipAD:
#     model = WinClipAD(**kwargs)
#     return model

# 在语义嵌入空间中拉近“正常图像与正常文本”，拉远“正常图像与异常文本”
class TripletLoss(nn.Module):   # 定义模块：Triplet Loss（三元组损失），是度量学习（metric learning）中的损失函数，用于让模型学会区分“相似样本”和“不相似样本”
    def __init__(self, margin=1.0):
        super(TripletLoss, self).__init__()
        self.margin = margin  # 定义一个显式边界

    def forward(self, anchor, positive, negative):  # anchor, positive, negative 都是张量，通常形状为 [batch_size, feature_dim]

        pos_distance = torch.sum((anchor - positive).pow(2), dim=1)  # 计算正样本距离，欧氏距离

        neg_distance = torch.sum((anchor - negative).pow(2), dim=1)  # 计算负样本距离

        loss = torch.relu(pos_distance - neg_distance + self.margin) # 控制“安全间距”——正样本和负样本之间必须至少相差 margin，模型才算满意

        return torch.mean(loss)  # 计算平均损失
    """
    使用三个输入:Anchor(锚点):一个样本的特征向量; Positive(正样本):与 Anchor 属于同类的样本; Negative(负样本):与 Anchor 属于不同类的样本。目标是：让 Anchor 与 Positive 更接近，让 Anchor 与 Negative 更远离

    """