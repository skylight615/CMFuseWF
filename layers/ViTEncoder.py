import torch
import numpy as np
import torch.nn as nn
import torch.nn.functional as F
from einops.layers.torch import Rearrange
from einops import repeat, rearrange
from src.VAERegressor.layers.HistoryAttention import HistoryInfoLayer

class WeatherPatchEmbedding(nn.Module):
    def __init__(
        self,
        patch_size,
        in_channels,
        patch_inner_dim,   # d
        channel_attr_dim,  # 16
        embed_dim,         # D
    ):
        super().__init__()
        self.p = patch_size
        self.C = in_channels

        self.patch_linear = nn.Linear(patch_size * patch_size, patch_inner_dim)
        self.fuse_linear = nn.Linear(self.C * (patch_inner_dim + channel_attr_dim), embed_dim)

        self.norm1 = nn.LayerNorm(patch_inner_dim)
        self.norm2 = nn.LayerNorm(embed_dim)

    def forward(self, x, channel_attr):
        B, C, H, W = x.shape
        p = self.p

        # Patchify
        x = x.view(B, C, H//p, p, W//p, p)
        x = x.permute(0, 2, 4, 1, 3, 5)
        x = x.reshape(B, H//p, W//p, C, p*p)

        # Spatial encoding
        x = self.patch_linear(x)
        x = self.norm1(x)
        # Concat channel attr
        ch = channel_attr.view(1, 1, 1, C, -1)
        ch = ch.expand(B, H//p, W//p, C, -1)
        x = torch.cat([x, ch], dim=-1) # [B, Hp, Wp, C, d + c_attr]
        x = x.flatten(3)  # [B, Hp, Wp, C*(d + c_attr)]
        # Channel-wise embedding
        x = self.fuse_linear(x) # [B, Hp, Wp, D]
        x = self.norm2(x) # [B, Hp, Wp, D]
        x = x.flatten(1, 2)  # [B, Hp*Wp, D]
        return x

class SpatialEncoder(nn.Module):
    def __init__(self, img_channels=1, img_size=(48, 64), channel_order=[], history_window=96, patch_size=8, embed_dim=256, 
                 temporal_dim=64, temporal_patch_size=8, temporal_layers=2, num_heads=8,
                 num_layers=6, latent_dim=32, dropout=0.1, spatial_return=False, test=False, use_cap=True):
        super(SpatialEncoder, self).__init__()
        self.img_size = img_size # （W，H）
        self.patch_size = patch_size
        self.embed_dim = embed_dim
        self.history_window = history_window
        self.temporal_dim = temporal_dim
        self.channel_order = channel_order
        self.use_cap = use_cap

        self.test = test
        self.temporal_patch_size = temporal_patch_size
        self.patch_shape = (img_size[0] // patch_size, img_size[1] // patch_size)
        self.num_patches = (self.patch_shape[0]) * (self.patch_shape[1])
        self.spatial_return = spatial_return

        # Patch embedding: (B, C, H, W) -> (B, N, D)
        nwp_patch_dim = (img_channels - 1) * patch_size * patch_size
        self.to_nwp_patch_embedding = nn.Sequential(
            Rearrange("b c (h p1) (w p2) -> b (h w) (p1 p2 c)", p1 = patch_size, p2 = patch_size),
            nn.LayerNorm(nwp_patch_dim),
            nn.Linear(nwp_patch_dim, embed_dim),
            nn.LayerNorm(embed_dim),
        )

        cap_patch_dim = 1 * patch_size * patch_size
        self.to_cap_patch_embedding = nn.Sequential(
            Rearrange("b c (h p1) (w p2) -> b (h w) (p1 p2 c)", p1 = patch_size, p2 = patch_size),
            nn.LayerNorm(cap_patch_dim),
            nn.Linear(cap_patch_dim, embed_dim),
            nn.LayerNorm(embed_dim),
        )
        self.historyInfoLayer = HistoryInfoLayer(
            n_dim=6, # mean, std, max, min, skewness, kurtosis
            feat_num=img_channels - 1, # nwp channels number
            time_steps=history_window,
            d_model=self.temporal_dim,
            patch_len=self.temporal_patch_size,
            e_layers=temporal_layers,
        )
        # Class token for global representation (used for regression & latent)
        self.cls_token = nn.Parameter(torch.randn(1, 1, embed_dim))

        # Position embedding
        self.pos_embed = nn.Parameter(torch.randn(1, self.num_patches + 1, embed_dim))
        self.dropout = nn.Dropout(dropout)

        # Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=embed_dim * 4,
            dropout=dropout,
            activation='gelu',
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.pool = 'mean'

        self._init_weights()

        self.weights_list = []

    def _init_weights(self):
        nn.init.normal_(self.cls_token, std=0.02)
        nn.init.normal_(self.pos_embed, std=0.02)
    
    def forward(self, xh, yh, x):
        # Patch embedding
        nwp = x[:, :-1, :, :]  # (B, C-1, H, W)
        cap = x[:, -1:, :, :]  # (B, 1, H, W)
        if self.history_window != 0:
            channel_weight = self.historyInfoLayer(xh, yh)  # (B, C-1, 1)
            nwp = nwp * channel_weight.unsqueeze(-1).unsqueeze(-1)  # (B, C-1, H, W)
        if self.test:
            print("Save channel weights...")
            self.weights_list.append(channel_weight.detach().cpu().numpy())
            torch.save(self.weights_list, './data/山西风电/info/weights_list.pt')
        # 使用历史注意力层处理 higher_x，得到权重 w
        nwp_x = self.to_nwp_patch_embedding(nwp)  # (B, H/P * W/P, D)
        if self.use_cap:
            cap_x = self.to_cap_patch_embedding(cap)  # (B, H/P * W/P, D)
            nwp_x = nwp_x.flatten(2)  # (B, N, D)
            cap_x = cap_x.flatten(2)  # (B, N, D)

            x = nwp_x + cap_x
        else:
            x = nwp_x.flatten(2)
        # nwp_x += self.pos_embed
        # cap_x += self.pos_embed
        # x = self.cross_attention(cap_x, nwp_x, nwp_x)[0] # (B, N, D)
        b, n, _ = x.shape
        # Add class token
        cls_tokens = repeat(self.cls_token, '1 1 d -> b 1 d', b = b)
        x = torch.cat([cls_tokens, x], dim=1)  # (B, N+1, D)

        # Add positional embedding
        x += self.pos_embed[:, :(n + 1)]
        x = self.dropout(x)

        # Transformer
        x = self.transformer(x)  # (B, N+1, D)
        x = x.mean(dim = 1)
        return x

class ViTEncoder(nn.Module):
    def __init__(self, img_channels=1, img_size=(48, 64), patch_size=8, embed_dim=256, num_heads=8,
                 num_layers=6, latent_dim=32, dropout=0.1, spatial_return=False):
        super(ViTEncoder, self).__init__()
        self.img_size = img_size # （W，H）
        self.patch_size = patch_size
        self.embed_dim = embed_dim
        self.patch_shape = (img_size[0] // patch_size, img_size[1] // patch_size)
        self.num_patches = (self.patch_shape[0]) * (self.patch_shape[1])
        self.spatial_return = spatial_return

        # Patch embedding: (B, C, H, W) -> (B, N, D)
        patch_dim = img_channels * patch_size * patch_size
        self.to_patch_embedding = nn.Sequential(
            Rearrange("b c (h p1) (w p2) -> b (h w) (p1 p2 c)", p1 = patch_size, p2 = patch_size),
            nn.LayerNorm(patch_dim),
            nn.Linear(patch_dim, embed_dim),
            nn.LayerNorm(embed_dim),
        )

        # Class token for global representation (used for regression & latent)
        self.cls_token = nn.Parameter(torch.randn(1, 1, embed_dim))

        # Position embedding
        self.pos_embed = nn.Parameter(torch.randn(1, self.num_patches + 1, embed_dim))
        self.dropout = nn.Dropout(dropout)

        # Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=embed_dim * 4,
            dropout=dropout,
            activation='gelu',
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.pool = 'mean'

        self._init_weights()

    def _init_weights(self):
        nn.init.normal_(self.cls_token, std=0.02)
        nn.init.normal_(self.pos_embed, std=0.02)

    def forward(self, x):
        # Patch embedding
        x = self.to_patch_embedding(x)  # (B, H/P * W/P, D)
        x = x.flatten(2)  # (B, N, D)
        b, n, _ = x.shape
        # Add class token
        cls_tokens = repeat(self.cls_token, '1 1 d -> b 1 d', b = b)
        x = torch.cat([cls_tokens, x], dim=1)  # (B, N+1, D)

        # Add positional embedding
        x += self.pos_embed[:, :(n + 1)]
        x = self.dropout(x)

        # Transformer
        x = self.transformer(x)  # (B, N+1, D)

        # Use [CLS] token for latent representation
        if self.spatial_return:
            spatial_token = x[:, 1:, :]
            return spatial_token.view(b, self.patch_shape[0], self.patch_shape[1], -1).permute(0, 3, 1, 2)
        else:
            x = x.mean(dim = 1) if self.pool == 'mean' else x[:, 0]
            return x
        

class CIViTEncoder(nn.Module):
    def __init__(self, img_channels=1, img_size=(48, 64), patch_size=8, embed_dim=256,
                 num_heads=8, num_layers=6, dropout=0.1, spatial_return=False):
        super().__init__()
        self.img_channels = img_channels
        self.img_size = img_size
        self.patch_size = patch_size
        self.spatial_return = spatial_return
        self.embed_dim = embed_dim

        # 验证 img_size 可被 patch_size 整除
        assert img_size[0] % patch_size == 0 and img_size[1] % patch_size == 0, \
            f"img_size {img_size} not divisible by patch_size {patch_size}"

        # 为每个通道创建独立的 ViTEncoder（处理单通道）
        self.channel_encoders = nn.ModuleList([
            ViTEncoder(
                img_channels=1,           # 关键：每个 encoder 只处理 1 通道
                img_size=img_size,
                patch_size=patch_size,
                embed_dim=embed_dim,
                num_heads=num_heads,
                num_layers=num_layers,
                dropout=dropout,
                spatial_return=spatial_return
            )
            for _ in range(img_channels)
        ])

    def forward(self, x):
        """
        x: [B, C, H, W]
        Returns:
            if spatial_return:
                [B, C, embed_dim, H//P, W//P]
            else:
                [B, C, embed_dim]
        """
        B, C, H, W = x.shape
        assert C == self.img_channels, f"Input channels {C} != {self.img_channels}"
        assert (H, W) == self.img_size, f"Input size {(H, W)} != {self.img_size}"

        outputs = []
        for c in range(C):
            # 提取第 c 个通道: [B, 1, H, W]
            x_c = x[:, c:c+1, :, :]
            # 送入独立 ViTEncoder
            out_c = self.channel_encoders[c](x_c)  # shape depends on spatial_return
            outputs.append(out_c)

        # 沿通道维度堆叠
        return torch.stack(outputs, dim=1)  # [B, C, ...]


class SharedCIViTEncoder(nn.Module):
    def __init__(self, img_channels=1, img_size=(48, 64), patch_size=8, embed_dim=256,
                 num_heads=8, num_layers=6, dropout=0.1, spatial_return=False):
        super().__init__()
        self.img_channels = img_channels
        self.img_size = img_size
        self.patch_size = patch_size
        self.embed_dim = embed_dim
        self.spatial_return = spatial_return

        H, W = img_size
        assert H % patch_size == 0 and W % patch_size == 0, \
            f"img_size {img_size} must be divisible by patch_size {patch_size}"
        self.patch_h = H // patch_size
        self.patch_w = W // patch_size
        self.num_patches = self.patch_h * self.patch_w

        # === 共享的 ViT 组件（处理单通道图像）===
        # Patch embedding for 1-channel input
        patch_dim = 1 * patch_size * patch_size  # 因为每次只输入1通道
        self.to_patch_embedding = nn.Sequential(
            Rearrange("b c (h p1) (w p2) -> b (h w) (p1 p2 c)", p1=patch_size, p2=patch_size),
            nn.LayerNorm(patch_dim),
            nn.Linear(patch_dim, embed_dim),
            nn.LayerNorm(embed_dim),
        )

        self.cls_token = nn.Parameter(torch.randn(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.randn(1, self.num_patches + 1, embed_dim))
        self.dropout = nn.Dropout(dropout)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=embed_dim * 4,
            dropout=dropout,
            activation='gelu',
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        self._init_weights()

    def _init_weights(self):
        nn.init.normal_(self.cls_token, std=0.02)
        nn.init.normal_(self.pos_embed, std=0.02)

    def forward_per_channel(self, x_c):
        """处理单通道输入 [B, 1, H, W] -> [B, D] 或 [B, D, h, w]"""
        B = x_c.shape[0]
        # Patch embedding
        x = self.to_patch_embedding(x_c)  # [B, N, D]
        # Add cls token
        cls_tokens = repeat(self.cls_token, '1 1 d -> b 1 d', b=B)
        x = torch.cat([cls_tokens, x], dim=1)  # [B, N+1, D]
        # Add pos embed
        x = x + self.pos_embed
        x = self.dropout(x)
        # Transformer
        x = self.transformer(x)  # [B, N+1, D]

        if self.spatial_return:
            spatial = x[:, 1:, :]  # [B, N, D]
            spatial = spatial.view(B, self.patch_h, self.patch_w, self.embed_dim)
            return spatial.permute(0, 3, 1, 2)  # [B, D, h, w]
        else:
            return x.mean(dim=1)  # [B, D]

    def forward(self, x):
        """
        x: [B, C, H, W]
        Returns:
            if spatial_return:
                [B, C, D, H//P, W//P]
            else:
                [B, C, D]
        """
        B, C, H, W = x.shape
        assert C == self.img_channels
        assert (H, W) == self.img_size

        outputs = []
        for c in range(C):
            x_c = x[:, c:c+1, :, :]  # [B, 1, H, W]
            out_c = self.forward_per_channel(x_c)  # [B, D] or [B, D, h, w]
            outputs.append(out_c)

        # Stack along channel dimension
        return torch.stack(outputs, dim=1)  # [B, C, D] or [B, C, D, h, w]