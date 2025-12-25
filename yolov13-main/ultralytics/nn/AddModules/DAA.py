import torch
import torch.nn as nn
import torch.nn.functional as F

class DynamicAxialAttention(nn.Module):
    """
    带残差连接的动态轴向注意力模块 (Dynamic Axial Attention Module with Residual Connection)
    """
    def __init__(self, channels, reduction=4, epsilon=1e-5):
        super(DynamicAxialAttention, self).__init__()
        self.channels = channels
        self.epsilon = epsilon

        # 控制器 (Controller)，用于动态生成注意力权重
        self.controller = nn.Sequential(
            nn.Conv2d(channels, channels // reduction, kernel_size=1, stride=1, padding=0),
            nn.ReLU(inplace=True),
        )
        
        # 预测行注意力和列注意力的参数
        self.row_attention_generator = nn.Conv2d(channels // reduction, channels, kernel_size=1, stride=1, padding=0)
        self.col_attention_generator = nn.Conv2d(channels // reduction, channels, kernel_size=1, stride=1, padding=0)

        self.softmax = nn.Softmax(dim=1)
        
        # 残差连接适配层（当通道数需要调整时使用，此处默认通道数不变）
        self.residual_adapt = nn.Identity()  # 若后续需要调整通道，可改为1x1卷积+BN

    def forward(self, x):
        # 保存原始输入用于残差连接
        residual = self.residual_adapt(x)
        
        N, C, H, W = x.size()

        # 1. 计算全局上下文信息
        global_context = F.adaptive_avg_pool2d(x, 1)

        # 2. 动态生成注意力权重
        control_features = self.controller(global_context)
        
        row_attention_weights = self.row_attention_generator(control_features)
        col_attention_weights = self.col_attention_generator(control_features)
        
        row_attention_weights = self.softmax(row_attention_weights.view(N, C, -1)).view(N, C, 1, 1)
        col_attention_weights = self.softmax(col_attention_weights.view(N, C, -1)).view(N, C, 1, 1)

        # 3. 应用轴向注意力
        x_row = torch.sum(x * row_attention_weights, dim=2, keepdim=True)
        x_col = torch.sum(x * col_attention_weights, dim=3, keepdim=True)

        # 4. 融合注意力图并与原始特征相乘
        attention_map = torch.sigmoid(x_row + x_col)
        out = x * attention_map
        
        # 5. 添加残差连接：注意力处理后的特征 + 原始输入特征
        out = out + residual

        return out