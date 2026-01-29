import torch
import torch.nn as nn
import torch.nn.functional as F
from src.VAERegressor.layers.ViTEncoder import SpatialEncoder
from src.VAERegressor.layers.CNNDecoder import Decoder
from src.VAERegressor.layers.LatentMLP import LatentMLP
from src.VAERegressor.layers.MOE import MoE


class CMFuseWF(nn.Module):
    def __init__(self, input_channels=1, latent_dim=32, history_window=96, output_dim=1, channel_order=[],
                 W=48, H=64, patch_size=4, embed_dim=256, temporal_dim=64, temporal_patch_size=8, temporal_layers=2,
                 num_heads=8, num_layers=6, num_experts=4,top_k=3, activate_decoder=True, use_cap=True):
        super(CMFuseWF, self).__init__()
        self.input_channels = input_channels
        self.latent_dim = latent_dim
        self.activate_decoder = activate_decoder
        self.use_cap = use_cap
        if not use_cap:
            self.input_channels -= 1  # 如果不使用 CAP，则减少一个输入通道
        # ViT Encoder
        self.spatial_encoder = SpatialEncoder(
            img_channels=input_channels,
            img_size=(W, H),
            channel_order=channel_order,
            history_window=history_window,
            patch_size=patch_size,
            embed_dim=embed_dim,
            temporal_dim=temporal_dim,
            temporal_patch_size=temporal_patch_size,
            temporal_layers=temporal_layers,
            num_heads=num_heads,
            num_layers=num_layers,
            latent_dim=latent_dim,
            use_cap=use_cap
        )
        if self.activate_decoder:
            self.latent_mlp = LatentMLP(
                embed_dim=embed_dim,
                latent_dim=latent_dim
            )
        else:
            self.latent_mlp = nn.Linear(embed_dim, latent_dim)
        # Decoder: 为了重建图像，我们仍用 CNN（更稳定）
        # 需要计算 CNN 解码器的初始特征图尺寸
        def conv_out_size(size):
            return (size + 2 * 1 - 3) // 2 + 1  # kernel=3, stride=2, padding=1

        h, w = H, W
        for _ in range(3):
            h, w = conv_out_size(h), conv_out_size(w)
        self.decoder = Decoder(input_channels, latent_dim, h, w)

        # Regression head
        self.regression_head = MoE(
            latent_dim=latent_dim,
            num_experts=num_experts,
            k=top_k
        )
        

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def forward(self, xh, yh, x):
        x = self.spatial_encoder(xh, yh, x)
        recon_x = None
        mu, logvar = None, None
        if self.activate_decoder:
            mu, logvar = self.latent_mlp(x)
            z = self.reparameterize(mu, logvar)
            recon_x = self.decoder(z)
            # pred_y, gates, lb_loss = self.regression_head(torch.cat([mu, logvar], dim=-1))  # 使用 mu 更稳定
            pred_y, gates, lb_loss = self.regression_head(mu+logvar)
        else:
            x = self.latent_mlp(x)
            pred_y, gates, lb_loss = self.regression_head(x)
        return recon_x, pred_y, mu, logvar, gates, lb_loss