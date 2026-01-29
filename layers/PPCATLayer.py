import torch
import torch.nn as nn
import torch.nn.functional as F


class HistoryAttentionLayer(nn.Module):
    def __init__(self, 
                 n_dim: int,  # 输入n的维度（需映射到d_model）
                 C: int,      # token数量（对应图中 [C, d] 的C）
                 d_model: int,  # 自注意力/交叉注意力的隐层维度d
                 lstm_hidden: int = 64):  # LSTM隐藏层维度
        super().__init__()
        self.C = C  # 保存token数量，用于后续维度匹配
        self.d_model = d_model

        # 1. 区域高阶信息处理：n维度映射 + 自注意力（C为token数）
        # 输入区域信息形状 [batch, T, C, n] → 先将n映射到d_model
        self.n_proj = nn.Linear(n_dim, d_model)  # 核心：n → d_model
        # 自注意力（输入是 [batch*T, C, d_model]，C为token数）
        self.self_attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=4,
            batch_first=True
        )
        # 自注意力后残差连接+归一化
        self.self_attn_norm = nn.LayerNorm(d_model)
        self.self_attn_ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Linear(d_model * 2, d_model)
        )
        self.self_attn_ffn_norm = nn.LayerNorm(d_model)

        # 2. 历史功率处理：LSTM + 投影（匹配d_model）
        self.lstm = nn.LSTM(
            input_size=1,  # 历史功率输入维度 [T, 1]
            hidden_size=lstm_hidden,
            batch_first=True,
            bidirectional=True  # 双向LSTM，捕捉前后时序依赖
        )
        self.lstm_bn = nn.BatchNorm1d(lstm_hidden * 2)  # 双向→2*hidden
        self.lstm_proj = nn.Linear(lstm_hidden * 2, d_model)  # 投影到d_model

        # 3. 交叉注意力：Q（功率特征）→ KV（区域token特征）
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=4,
            batch_first=True
        )
        # 交叉注意力后残差连接+归一化
        self.cross_attn_norm = nn.LayerNorm(d_model)

        # 4. 输出投影：[batch, C, d_model] → [batch, C, 1]（对应图中输出w）
        self.output_proj = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, 1)
        )

    def forward(self, patch_info: torch.Tensor, history_power: torch.Tensor):
        """
        输入:
            patch_info: 区域高阶信息，形状 [batch, T, C, n]
                        batch=批次大小，T=历史时刻数，C=token数量，n=输入维度（需映射到d_model）
            history_power: 历史真实功率，形状 [batch, T, 1]
        输出:
            w: 输出权重，形状 [batch, C, 1]（对应图中 [C, 1]）
        """
        batch_size, T, C, n = patch_info.shape  # 解析维度：[B, T, C, n]

        # ========== 1. 区域高阶信息处理：n→d_model映射 + 自注意力 ==========
        # Step1: n维度映射（每个token的n→d_model）
        # 形状调整：[B, T, C, n] → [B*T, C, n]（批量处理每个时刻的token）
        patch_reshaped = patch_info.reshape(batch_size * T, C, n)
        # n→d_model：[B*T, C, n] → [B*T, C, d_model]（核心映射）
        patch_proj = self.n_proj(patch_reshaped)

        # Step2: 自注意力（对C个token做自注意力，捕捉token间依赖）
        # 自注意力输入/输出：[B*T, C, d_model]
        self_attn_out, _ = self.self_attn(
            query=patch_proj,
            key=patch_proj,
            value=patch_proj,
            need_weights=False
        )
        # 残差连接 + 归一化 + 前馈网络
        patch_self_attn = self.self_attn_norm(patch_proj + self_attn_out)
        patch_self_attn = self.self_attn_ffn_norm(patch_self_attn + self.self_attn_ffn(patch_self_attn))

        # Step3: 时序聚合（对T个时刻取平均，得到 [B, C, d_model]）
        # 形状调整：[B*T, C, d_model] → [B, T, C, d_model] → [B, C, d_model]
        region_token_embed = patch_self_attn.reshape(batch_size, T, C, self.d_model)
        region_token_embed = region_token_embed.mean(dim=1)  # 时序平均聚合

        # ========== 2. 历史功率处理：LSTM + 投影 ==========
        # Step1: LSTM捕捉时序依赖
        lstm_out, (h_n, _) = self.lstm(history_power)  # lstm_out: [B, T, 2*lstm_hidden]
        # 双向LSTM取最后时刻的双向输出：[B, 2*lstm_hidden]
        lstm_last = torch.cat([h_n[0], h_n[1]], dim=-1)

        # Step2: 归一化 + 投影到d_model（匹配交叉注意力维度）
        lstm_proj = self.lstm_bn(lstm_last)  # [B, 2*lstm_hidden]
        power_feat = self.lstm_proj(lstm_proj)  # [B, d_model]
        # 调整为交叉注意力的Q形状：[B, 1, d_model]（1个query对应C个token）
        power_feat = power_feat.unsqueeze(1)

        # ========== 3. 交叉注意力：功率特征（Q）→ 区域token（KV） ==========
        # Q: [B, 1, d_model]，KV: [B, C, d_model]
        cross_attn_out, _ = self.cross_attn(
            query=power_feat,
            key=region_token_embed,
            value=region_token_embed,
            need_weights=False
        )
        # 残差连接 + 归一化
        cross_attn_out = self.cross_attn_norm(power_feat + cross_attn_out)
        # 扩展维度：[B, 1, d_model] → [B, C, d_model]（与token数C对齐）
        cross_attn_expanded = cross_attn_out.repeat(1, C, 1)

        # ========== 4. 输出投影：[B, C, d_model] → [B, C, 1] ==========
        w = self.output_proj(region_token_embed + cross_attn_expanded)  # 融合token特征和交叉注意力结果

        return w