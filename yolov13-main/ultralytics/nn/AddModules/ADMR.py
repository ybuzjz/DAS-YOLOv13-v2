import torch
import torch.nn as nn
import torch.nn.functional as F

class FeatureCalibration(nn.Module):

    def __init__(self, c):
        super().__init__()
        self.alpha = nn.Parameter(torch.ones(1, c, 1, 1)) 
        self.beta = nn.Parameter(torch.zeros(1, c, 1, 1))  

    def forward(self, x):

        mean = x.mean(dim=[2,3], keepdim=True)
        var = x.var(dim=[2,3], keepdim=True) + 1e-5
        x = (x - mean) / var.sqrt()
        return x * self.alpha + self.beta 


class AttentionGate(nn.Module):

    def __init__(self, c):
        super().__init__()
        self.gate = nn.Sequential(
            nn.Conv2d(c, c, 1),  
            nn.Sigmoid()
        )

    def forward(self, x):
        return x * self.gate(x)  


class AdaptiveDynamicMBRConv_Res_CoAt(nn.Module):
    def __init__(self, c1, c2, rep_scale=4, reduction=8):
        super().__init__()
        self.residual_adapt = nn.Identity() if c1 == c2 else nn.Sequential(
            nn.Conv2d(c1, c2, 1, bias=False),
            nn.BatchNorm2d(c2)
        )
        
        r = rep_scale
        self.conv1 = nn.Conv2d(c1, c2 * r, 1)
        self.conv3 = nn.Conv2d(c1, c2 * r, 3, 1, 1)
        self.conv5 = nn.Conv2d(c1, c2 * r, 5, 1, 2)
        
        self.calib1 = FeatureCalibration(c2 * r)
        self.calib3 = FeatureCalibration(c2 * r)
        self.calib5 = FeatureCalibration(c2 * r)
        
        self.conv1_bn = nn.BatchNorm2d(c2 * r)
        self.conv3_bn = nn.BatchNorm2d(c2 * r)
        self.conv5_bn = nn.BatchNorm2d(c2 * r)
        self.weight_generator = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(c1, c1 // reduction, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(c1 // reduction, 3, 1, bias=True),
            nn.Softmax(dim=1)
        )
        self.branch_bias = nn.Parameter(torch.ones(3))
        
        self.attn_gate = AttentionGate(c2 * r)
        

        self.conv_out = nn.Conv2d(c2 * r * 6, c2, 1)

    def forward(self, x):
        residual = self.residual_adapt(x)
        
        # 多分支特征提取
        x1, x3, x5 = self.conv1(x), self.conv3(x), self.conv5(x)
        
        x1 = self.calib1(x1)
        x3 = self.calib3(x3)
        x5 = self.calib5(x5)
        
        # BN层处理
        x1_bn, x3_bn, x5_bn = self.conv1_bn(x1), self.conv3_bn(x3), self.conv5_bn(x5)
        
        # 注意力门控（强化重要特征）
        x1, x3, x5 = self.attn_gate(x1), self.attn_gate(x3), self.attn_gate(x5)
        x1_bn, x3_bn, x5_bn = self.attn_gate(x1_bn), self.attn_gate(x3_bn), self.attn_gate(x5_bn)
        
        # 动态权重机制
        base_weights = self.weight_generator(x)
        adaptive_weights = base_weights * F.softmax(self.branch_bias, dim=0).view(1,3,1,1)
        w1, w2, w3 = adaptive_weights[:, 0:1], adaptive_weights[:, 1:2], adaptive_weights[:, 2:3]

        y1 = torch.cat([x1, x1_bn], dim=1)
        y2 = torch.cat([x3, x3_bn], dim=1)
        y3 = torch.cat([x5, x5_bn], dim=1)
        
        y1 = y1 * w1
        y2 = y2 * w2
        y3 = y3 * w3
  

        out = self.conv_out(torch.cat([y1, y2, y3], dim=1))
        
        return out + residual