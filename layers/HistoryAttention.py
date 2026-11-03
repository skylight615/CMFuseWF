import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from math import sqrt

# ========== Timexer 注意力组件（原 src/TSModels/layers/SelfAttention_Family.py、Embed.py，按需收编） ==========
class TriangularCausalMask():
    def __init__(self, B, L, device="cpu"):
        mask_shape = [B, 1, L, L]
        with torch.no_grad():
            self._mask = torch.triu(torch.ones(mask_shape, dtype=torch.bool), diagonal=1).to(device)

    @property
    def mask(self):
        return self._mask


class FullAttention(nn.Module):
    def __init__(self, mask_flag=True, factor=5, scale=None, attention_dropout=0.1, output_attention=False):
        super(FullAttention, self).__init__()
        self.scale = scale
        self.mask_flag = mask_flag
        self.output_attention = output_attention
        self.dropout = nn.Dropout(attention_dropout)

    def forward(self, queries, keys, values, attn_mask, tau=None, delta=None):
        B, L, H, E = queries.shape
        _, S, _, D = values.shape
        scale = self.scale or 1. / sqrt(E)

        scores = torch.einsum("blhe,bshe->bhls", queries, keys)

        if self.mask_flag:
            if attn_mask is None:
                attn_mask = TriangularCausalMask(B, L, device=queries.device)

            scores.masked_fill_(attn_mask.mask, -np.inf)

        A = self.dropout(torch.softmax(scale * scores, dim=-1))
        V = torch.einsum("bhls,bshd->blhd", A, values)

        if self.output_attention:
            return V.contiguous(), A
        else:
            return V.contiguous(), None


class AttentionLayer(nn.Module):
    def __init__(self, attention, d_model, n_heads, d_keys=None,
                 d_values=None):
        super(AttentionLayer, self).__init__()

        d_keys = d_keys or (d_model // n_heads)
        d_values = d_values or (d_model // n_heads)

        self.inner_attention = attention
        self.query_projection = nn.Linear(d_model, d_keys * n_heads)
        self.key_projection = nn.Linear(d_model, d_keys * n_heads)
        self.value_projection = nn.Linear(d_model, d_values * n_heads)
        self.out_projection = nn.Linear(d_values * n_heads, d_model)
        self.n_heads = n_heads

    def forward(self, queries, keys, values, attn_mask, tau=None, delta=None):
        B, L, _ = queries.shape
        _, S, _ = keys.shape
        H = self.n_heads

        queries = self.query_projection(queries).view(B, L, H, -1)
        keys = self.key_projection(keys).view(B, S, H, -1)
        values = self.value_projection(values).view(B, S, H, -1)

        out, attn = self.inner_attention(
            queries,
            keys,
            values,
            attn_mask,
            tau=tau,
            delta=delta
        )
        out = out.view(B, L, -1)

        return self.out_projection(out), attn


class PositionalEmbedding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super(PositionalEmbedding, self).__init__()
        # Compute the positional encodings once in log space.
        pe = torch.zeros(max_len, d_model).float()
        pe.require_grad = False

        position = torch.arange(0, max_len).float().unsqueeze(1)
        div_term = (torch.arange(0, d_model, 2).float()
                    * -(math.log(10000.0) / d_model)).exp()

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)

        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)

    def forward(self, x):
        return self.pe[:, :x.size(1)]

# ========== 复用Timexer的EnEmbedding（简化版，适配当前场景） ==========
class EnEmbeddingTimexer(nn.Module):
    def __init__(self, d_model, patch_len, dropout):
        super().__init__()
        self.d_model = d_model
        self.patch_len = patch_len
        # 数值嵌入：每个patch（长度patch_len）→ d_model维
        self.value_embedding = nn.Linear(patch_len, d_model, bias=False)
        # 全局Token：捕捉全局时序信息（类似Timexer的glb_token）
        self.glb_token = nn.Parameter(torch.randn(1, 1, d_model))  # 适配(B*C-1, 1, d_model)
        self.position_embedding = PositionalEmbedding(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        # x输入格式：(B*C-1, T, n_dim) → 此处n_dim=6（统计量维度）
        Bx, T, n_dim = x.shape
        # 1. 时序分块（Patching）：按最后一维（n_dim=6）切分？不！Timexer是按时间步T切分
        # 修正：按时间步T分块，每个patch是(T的一段, n_dim)，所以先调整维度为(Bx, n_dim, T)
        x = x.permute(0, 2, 1)  # (Bx, 6, T) → 适配unfold的时间步维度
        # 分块：time_dim=-1（T维度），切分为patch_len长度的块
        x = x.unfold(dimension=-1, size=self.patch_len, step=self.patch_len)  # (Bx, 6, patch_num, patch_len)
        patch_num = x.shape[2]
        # 调整维度：(Bx, 6, patch_num, patch_len) → (Bx*patch_num, 6, patch_len)
        x = x.reshape(Bx * patch_num, n_dim, self.patch_len)
        # 2. 数值嵌入：每个patch的时序维度（patch_len）→ d_model
        x = self.value_embedding(x)  # (Bx*patch_num, 6, d_model)
        # 调整维度：(Bx*patch_num, 6, d_model) → (Bx*patch_num, d_model, 6) → (Bx*patch_num, 6, d_model)
        x = x.transpose(1, 2)  # (Bx*patch_num, d_model, 6) → 不对，重新调整：
        x = x.reshape(Bx, patch_num, n_dim, self.d_model)  # (Bx, patch_num, 6, d_model)
        x = x.mean(dim=2)  # 统计量维度平均（6维→1维）→ (Bx, patch_num, d_model)
        # 3. 位置编码
        x = x + self.position_embedding(x)  # (Bx, patch_num, d_model)
        # 4. 拼接全局Token
        glb = self.glb_token.repeat(Bx, 1, 1)  # (Bx, 1, d_model)
        x = torch.cat([x, glb], dim=1)  # (Bx, patch_num+1, d_model)
        return self.dropout(x), patch_num + 1  # 返回编码后特征+序列长度（patch_num+1）

# ========== 复用Timexer的EncoderLayer和Encoder（简化版，保留核心逻辑） ==========
class EncoderLayerTimexer(nn.Module):
    def __init__(self, d_model, n_heads, d_ff=2048, dropout=0.1, activation="gelu"):
        super().__init__()
        # 自注意力层（Timexer核心：捕捉patch间依赖）
        self.self_attention = AttentionLayer(
            FullAttention(False, factor=5, attention_dropout=dropout, output_attention=False),
            d_model, n_heads
        )
        # FFN层（特征增强）
        self.conv1 = nn.Conv1d(in_channels=d_model, out_channels=d_ff, kernel_size=1)
        self.conv2 = nn.Conv1d(in_channels=d_ff, out_channels=d_model, kernel_size=1)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        self.activation = F.gelu if activation == "gelu" else F.relu

    def forward(self, x):
        # 自注意力：(Bx, L, d_model) → (Bx, L, d_model)
        x = x + self.dropout(self.self_attention(x, x, x, attn_mask=None)[0])
        x = self.norm1(x)
        # FFN：(Bx, L, d_model) → (Bx, L, d_model)
        y = x.transpose(-1, 1)  # (Bx, d_model, L)
        y = self.dropout(self.activation(self.conv1(y)))
        y = self.dropout(self.conv2(y)).transpose(-1, 1)  # (Bx, L, d_model)
        return self.norm2(x + y)

class EncoderTimexer(nn.Module):
    def __init__(self, layers, norm_layer=None):
        super().__init__()
        self.layers = nn.ModuleList(layers)
        self.norm = norm_layer

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        if self.norm is not None:
            x = self.norm(x)
        return x

# ========== 修改后的HistoryInfoLayer ==========
class HistoryInfoLayer(nn.Module):
    def __init__(self, 
                 n_dim: int = 6,  # 每个特征的统计维度（固定为6）
                 feat_num: int = 16,  # C-1（特征通道数）
                 time_steps: int = 96,  # T（时间步数）
                 d_model: int = 64,  # 注意力/嵌入维度（与Timexer一致）
                 patch_len: int = 8,  # Timexer分块长度（需整除time_steps）
                 n_heads: int = 1,  # 注意力头数
                 e_layers: int = 2,  # Encoder层数
                 d_ff: int = 128,  # FFN隐藏层维度
                 dropout: float = 0.1
                 ): 
        super().__init__()
        self.feat_num = feat_num
        self.time_steps = time_steps
        self.d_model = d_model
        self.patch_len = patch_len
        # 校验：time_steps必须是patch_len的整数倍（Timexer分块要求）
        assert time_steps % patch_len == 0, f"time_steps={time_steps} 必须是 patch_len={patch_len} 的整数倍"

        # ========== 1. Timexer风格：时序分块+嵌入（替代原feat_time_projs） ==========
        self.en_embedding = EnEmbeddingTimexer(
            d_model=d_model,
            patch_len=patch_len,
            dropout=dropout
        )

        # ========== 2. Timexer风格：Encoder注意力编码（替代原LSTM时序提取） ==========
        self.encoder = EncoderTimexer(
            [
                EncoderLayerTimexer(
                    d_model=d_model,
                    n_heads=n_heads,
                    d_ff=d_ff,
                    dropout=dropout,
                    activation="gelu"
                )
                for _ in range(e_layers)
            ],
            norm_layer=nn.LayerNorm(d_model)
        )

        # ========== 3. 历史功率处理（沿用原逻辑，适配新编码维度） ==========
        self.power_proj = nn.Sequential(
            nn.LayerNorm(1),
            nn.Linear(1, d_model),
            nn.GELU()
        )
        # 功率时序编码也用Timexer风格（可选，保持一致性）
        self.power_embedding = EnEmbeddingTimexer(
            d_model=d_model,
            patch_len=patch_len,
            dropout=dropout
        )
        self.power_encoder = EncoderTimexer(
            [
                EncoderLayerTimexer(
                    d_model=d_model,
                    n_heads=n_heads,
                    d_ff=d_ff,
                    dropout=dropout,
                    activation="gelu"
                )
            ],
            norm_layer=nn.LayerNorm(d_model)
        )
        
        # ========== 4. 通道权重生成（调整输入维度适配Timexer编码输出） ==========
        # Timexer编码后全局特征维度：d_model（全局Token的维度）
        in_dim = feat_num * d_model
        # 隐层维度：取输入维度的 1/2 或 1倍（平衡表达能力和复杂度）
        hidden_dim = in_dim // 2  # 简化原则：不膨胀，仅适度转换
        self.channel_weight_proj = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),  # 仅1层隐层
            nn.LayerNorm(hidden_dim),       # 归一化提升稳定性（可选，建议保留）
            nn.GELU(),                      # 激活函数
            nn.Dropout(dropout),            # 防止过拟合（可选，按需求开启）
            nn.Linear(hidden_dim, feat_num) # 直接映射到通道数
        )

    def forward(self, higher_x: torch.Tensor, history_power: torch.Tensor = None):
        """
        输入:
            higher_x: 高阶统计特征，形状 (B, T, C-1, 6) → B=批次，T=时间步，C-1=特征数，6=统计量
            history_power: 历史功率，形状 (B, T, 1) 或 (B, T) 或 None
        输出:
            channel_weights: 通道权重 (B, feat_num)
        """
        B, T, C_minus_1, _ = higher_x.shape
        # 维度校验（确保输入符合预期）
        assert C_minus_1 == self.feat_num, f"特征数不匹配：输入{C_minus_1}，初始化{self.feat_num}"
        assert T == self.time_steps, f"时间步数不匹配：输入{T}，初始化{self.time_steps}"

        # ========== 1. 特征维度调整：适配Timexer编码 ==========
        # (B, T, C-1, 6) → (B*C-1, T, 6)：每个特征独立编码（保留特征独立性）
        higher_x_flat = higher_x.permute(0, 2, 1, 3).flatten(0, 1)  # (B*feat_num, T, 6)

        # ========== 2. Timexer风格：分块+嵌入+注意力编码 ==========
        # 分块+嵌入：(B*feat_num, T, 6) → (B*feat_num, L, d_model)，L=patch_num+1
        embed_out, L = self.en_embedding(higher_x_flat)
        # 注意力编码：(B*feat_num, L, d_model) → (B*feat_num, L, d_model)
        enc_out = self.encoder(embed_out)
        # 提取全局Token（最后一个位置）作为特征全局表示
        feat_global = enc_out[:, -1, :]  # (B*feat_num, d_model)
        # 恢复维度：(B*feat_num, d_model) → (B, feat_num, d_model)
        feat_global = feat_global.reshape(B, self.feat_num, self.d_model)

        # ========== 3. 历史功率处理（Timexer风格编码，鲁棒性优化） ==========
        power_feat = None
        if history_power is not None:
            # 维度鲁棒性处理：确保输入为 (B, T, 1)
            if history_power.dim() == 2:  # 若输入是 (B, T)，添加特征维
                history_power = history_power.unsqueeze(-1)  # (B, T) → (B, T, 1)
            elif history_power.dim() != 3:  # 避免非预期维度（如 (B, T, 2)）
                raise ValueError(f"history_power 维度错误：预期 (B,T) 或 (B,T,1)，实际 {history_power.shape}")
            
            # 功率嵌入：(B, T, 1) → (B, T, d_model)
            power_embed = self.power_proj(history_power)  # 先映射到 d_model 维
            # Timexer编码：(B, T, d_model) → (B, L, d_model)（L=patch_num+1）
            power_embed_timexer, _ = self.power_embedding(power_embed)
            power_enc = self.power_encoder(power_embed_timexer)
            # 提取全局Token：(B, L, d_model) → (B, d_model) → (B, 1, d_model)（与feat_global维度对齐）
            power_feat = power_enc[:, -1, :].unsqueeze(1)  # (B, 1, d_model)
        else:
            # 兜底逻辑：无功率输入时，用所有特征的全局均值作为伪功率特征
            power_feat = feat_global.mean(dim=1, keepdim=True)  # (B, 1, d_model)

        # ========== 4. 通道权重生成（简化版单隐层MLP） ==========
        # 相似度计算：逐维度点积（衡量通道与功率的关联度）→ (B, feat_num, d_model)
        channel_power_sim = feat_global * power_feat
        # 展平：(B, feat_num, d_model) → (B, feat_num*d_model)（适配MLP输入）
        sim_flat = channel_power_sim.flatten(1)
        # 单隐层MLP映射：(B, in_dim) → (B, feat_num)
        raw_weights = self.channel_weight_proj(sim_flat)
        # Softmax归一化：确保权重和为1（适合通道加权融合场景）
        channel_weights = F.softmax(raw_weights, dim=1)

        return channel_weights