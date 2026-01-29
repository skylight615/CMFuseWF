import torch
import torch.nn as nn


class TemporalEmbed(nn.Module):
    def __init__(self, history_window, future_window, channels, dropout=0.1) -> None:
        super(TemporalEmbed, self).__init__()
        self.target_id = history_window
        self.window_size = history_window + future_window + 1
        self.channels = channels
        self.temporal_layers = nn.ModuleList()
        for _ in range(channels):
            hidden_dim = max(1, self.window_size // 2)
            self.temporal_layers.append(
                nn.Sequential(
                    nn.Linear(self.window_size, hidden_dim),
                    nn.GELU(),
                    nn.Linear(hidden_dim, 1),
                    nn.GELU(),
                    nn.Dropout(dropout)
                )
            )
        self.norm1 = nn.LayerNorm(channels)

    def forward(self, x):
        # x: [b, t, c, h, w], pred_time is the mid of t
        B, T, C, H, W = x.shape

        # 取目标帧作为残差连接
        residual = x[:, self.target_id, :, :, :]  # [B, C, H, W]

        # 初始化输出张量
        out = torch.zeros(B, C, H, W, device=x.device)

        # 对每个通道独立处理
        for c in range(C):
            # 提取第 c 通道: [B, T, H, W]
            channel_data = x[:, :, c, :, :]

            # reshape: [B, T, H, W] -> [B * H * W, T]
            channel_data_flat = channel_data.permute(0, 2, 3, 1).reshape(B * H * W, T)

            # 通过 MLP
            embedded = self.temporal_layers[c](channel_data_flat)  # [B*W*H, 1]

            # reshape 回 [B, W, H]
            out[:, c, :, :] = embedded.view(B, H, W)

        # 残差连接：与目标帧相加
        out = out + residual  # [B, C, H, W]

        # LayerNorm 在通道维度上（C 维度）
        # 需要将 C 维度放到最后进行 LayerNorm
        out = out.permute(0, 2, 3, 1)  # [B, H, W, C]
        out = self.norm1(out)           # LayerNorm on last dim (C)
        out = out.permute(0, 3, 1, 2)   # [B, C, H, W]

        return out