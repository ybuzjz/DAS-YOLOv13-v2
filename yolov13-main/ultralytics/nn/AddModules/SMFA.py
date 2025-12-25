import torch
import torch.nn as nn
import torch.nn.functional as F

class DMlp(nn.Module):
    def __init__(self, dim, growth_rate=2.0):
        super().__init__()
        hidden_dim = int(dim * growth_rate)
        self.conv_0 = nn.Sequential(
            nn.Conv2d(dim, hidden_dim, 3, 1, 1, groups=dim),
            nn.Conv2d(hidden_dim, hidden_dim, 1, 1, 0)
        )
        self.act = nn.GELU()
        self.conv_1 = nn.Conv2d(hidden_dim, dim, 1, 1, 0)

    def forward(self, X₂):  
        y_h = self.conv_0(X₂)  
        y_h = self.act(y_h)
        y_d = self.conv_1(y_h)  
        return y_d

class SMFA(nn.Module):
    def __init__(self, c1, c2, *args):
        super(SMFA, self).__init__()
        self.dim = c1 if c1 == c2 else c2
        self.Conv1_0 = nn.Conv2d(self.dim, self.dim * 2, 1, 1, 0)  
        self.Conv1_1 = nn.Conv2d(self.dim, self.dim, 1, 1, 0)      
        self.Conv1_2 = nn.Conv2d(self.dim, self.dim, 1, 1, 0)      
        self.lde = DMlp(self.dim, 2)
        self.DWConv = nn.Conv2d(self.dim, self.dim, 3, 1, 1, groups=self.dim)  
        self.GELU = nn.GELU()  
        
        self.down_scale = 4 if len(args) == 0 else args[0]
        self.m = nn.MaxPool2d(kernel_size=self.down_scale, stride=self.down_scale)  
        
        self.alpha = nn.Parameter(torch.ones((1, self.dim, 1, 1)))
        self.belt = nn.Parameter(torch.zeros((1, self.dim, 1, 1)))

    def forward(self, x):  
        _, _, h, w = x.shape
        X₂, X₁ = self.Conv1_0(x).chunk(2, dim=1)  
        
        X₁_pooled = self.m(X₁) 
        target_h, target_w = h // self.down_scale, w // self.down_scale
        if X₁_pooled.shape[2] != target_h or X₁_pooled.shape[3] != target_w:
            X₁_pooled = F.interpolate(X₁_pooled, size=(target_h, target_w), mode='nearest')
        x_s = self.DWConv(X₁_pooled)  
        
        x_v = torch.var(X₁, dim=(-2, -1), keepdim=True)  
        x_l = X₁ * F.interpolate(
            self.GELU(self.Conv1_1(x_s * self.alpha + x_v * self.belt)), 
            size=(h, w), mode='nearest'  
        )
        
        y_d = self.lde(X₂) 
        
        return self.Conv1_2(x_l + y_d)

