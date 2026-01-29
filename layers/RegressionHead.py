import torch
import torch.nn as nn
import torch.nn.functional as F

class RegressionHead(nn.Module):
    def __init__(self, latent_dim, output_dim=1):
        super(RegressionHead, self).__init__()
        hidden_dim1 = latent_dim // 4
        hidden_dim2 = latent_dim // 4
        self.fc1 = nn.Linear(latent_dim, hidden_dim1)
        self.fc2 = nn.Linear(hidden_dim1, hidden_dim2)
        self.fc3 = nn.Linear(hidden_dim2, output_dim)
        # self.norm1 = nn.LayerNorm(128)
        # self.norm2 = nn.LayerNorm(32)

    def forward(self, x):
        # x = self.norm1(F.relu(self.fc1(x)))
        # x = self.norm2(F.relu(self.fc2(x)))
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.fc3(x)  # 线性输出
    
class CIRegressionHead(nn.Module):
    def __init__(self, latent_dim, input_channels, output_dim=1, 
                 num_heads=1, dropout=0.1, fusion_mode='in-context'):
        """
        Args:
            latent_dim (int): 每个通道的 latent 维度 D
            input_channels (int): 通道数 C（必须指定）
            output_dim (int): 回归输出维度
            fusion_mode (str): 'attention' 或 'mlp'
        """
        super().__init__()
        self.latent_dim = latent_dim
        self.input_channels = input_channels
        self.fusion_mode = fusion_mode

        if fusion_mode == 'attention':
            self.query = nn.Parameter(torch.randn(1, 1, latent_dim))
            self.attn = nn.MultiheadAttention(
                latent_dim, num_heads, dropout=dropout, batch_first=True
            )
            self.norm = nn.LayerNorm(latent_dim)
            
        elif fusion_mode == 'mlp':
            # Flatten all channels and project back
            self.flatten_fusion = nn.Sequential(
                nn.Linear(input_channels * latent_dim, latent_dim * 4),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(latent_dim * 4, latent_dim),
                nn.ReLU(),
                nn.Dropout(dropout)
            )
            self.norm = nn.LayerNorm(latent_dim)
        elif fusion_mode == 'in-context':
            self.reg_token = nn.Parameter(torch.randn(1, 1, latent_dim))
            encoder_layer = nn.TransformerEncoderLayer(
                d_model=latent_dim,
                nhead=num_heads,
                dim_feedforward=latent_dim * 4,
                dropout=dropout,
                activation='gelu',
                batch_first=True
            )
            self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=1)
        else:
            raise ValueError(f"fusion_mode must be 'attention' or 'mlp', got {fusion_mode}")

        # 回归头
        self.regressor = nn.Sequential(
            nn.Linear(latent_dim, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 32),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, output_dim)
        )
        self._init_weights()

    def _init_weights(self):
        if hasattr(self, 'query'):
            nn.init.normal_(self.query, std=0.02)
        if hasattr(self, 'reg_token'):
            nn.init.normal_(self.reg_token, std=0.02)
        for m in self.regressor:
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.constant_(m.bias, 0.0)
        # MLP 融合层已由 Sequential 自动初始化

    def forward(self, x):
        """
        x: [B, C, D] — 注意 C 必须等于 self.input_channels
        """
        B, C, D = x.shape
        assert C == self.input_channels, f"Expected {self.input_channels} channels, got {C}"

        if self.fusion_mode == 'attention':
            query = self.query.expand(B, -1, -1)  # [B, 1, D]
            x = self.norm(x)
            attn_out, _ = self.attn(query, x, x)
            fused = attn_out.squeeze(1)  # [B, D]

        elif self.fusion_mode == 'mlp':
            x = self.norm(x)
            x_flat = x.view(B, -1)  # [B, C*D]
            fused = self.flatten_fusion(x_flat)  # [B, D]

        elif self.fusion_mode == 'in-context':
            x_with_token = torch.cat([self.reg_token.expand(B, -1, -1), x], dim=1)  # [B, C+1, D]
            attn_out = self.transformer(x_with_token)
            # use the regression token to predict
            fused = attn_out[:, 0, :]
        return self.regressor(fused)

class VQRegressionHead(nn.Module):
    def __init__(self, latent_dim, input_height, input_width, output_dim=1, conv_hidden_dims=[128, 32]):
        """
        Args:
            latent_dim (int): 输入通道数 C
            input_height (int): 输入特征图高度 H
            input_width (int): 输入特征图宽度 W
            output_dim (int): 回归输出维度（默认 1）
            conv_hidden_dims (list): 1x1 卷积的中间通道数，用于降维
        """
        super(VQRegressionHead, self).__init__()
        
        # 构建 1x1 卷积序列（用于通道压缩，不改变 H, W）
        layers = []
        in_ch = latent_dim
        for out_ch in conv_hidden_dims:
            layers.extend([
                nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(inplace=True)
            ])
            in_ch = out_ch
        
        self.conv_layers = nn.Sequential(*layers)
        self.final_channels = conv_hidden_dims[-1] if conv_hidden_dims else latent_dim

        # 计算展平后的维度：final_channels * H * W
        flattened_dim = self.final_channels * input_height * input_width

        # 回归 MLP
        hidden_dim1 = flattened_dim // 4
        hidden_dim2 = hidden_dim1 // 4
        self.regressor = nn.Sequential(
            nn.Linear(flattened_dim, hidden_dim1),
            nn.GELU(),
            nn.Linear(hidden_dim1, hidden_dim2),
            nn.GELU(),
            nn.Linear(hidden_dim2, output_dim)
        )

    def forward(self, x):
        """
        x: [B, C, H, W] — 注意 H, W 必须与初始化时传入的 input_height, input_width 一致
        """
        B, C, H, W = x.shape
        # 可选：加入断言检查尺寸一致性（调试用）
        # assert (H, W) == (self.input_height, self.input_width), f"Input spatial size {(H, W)} doesn't match expected {(self.input_height, self.input_width)}"
        # 通道压缩（保持空间分辨率）
        x = self.conv_layers(x)  # [B, final_channels, H, W]
        # 展平所有空间和通道维度
        x = x.view(B, -1)  # [B, final_channels * H * W]
        x = self.regressor(x)
        # 回归输出
        return x