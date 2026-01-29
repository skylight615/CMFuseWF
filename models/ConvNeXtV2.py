import torch
import torch.nn as nn
import torch.nn.functional as F
from einops.layers.torch import Rearrange
from einops import repeat
import math
from ..layers.ConvNext2Encoder import ConvNeXtV2Encoder

def posemb_sincos_2d(h, w, dim, temperature: int = 10000, dtype = torch.float32):
    y, x = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")
    assert (dim % 4) == 0, "feature dimension must be multiple of 4 for sincos emb"
    omega = torch.arange(dim // 4) / (dim // 4 - 1)
    omega = 1.0 / (temperature ** omega)

    y = y.flatten()[:, None] * omega[None, :]
    x = x.flatten()[:, None] * omega[None, :]
    pe = torch.cat((x.sin(), x.cos(), y.sin(), y.cos()), dim=1)
    return pe.type(dtype)

class ViTEncoder(nn.Module):
    def __init__(self, img_channels=1, img_size=(48, 64), patch_size=8, embed_dim=256, num_heads=8,
                 num_layers=6, latent_dim=32, dropout=0.1):
        super(ViTEncoder, self).__init__()
        self.img_size = img_size # （W，H）
        self.patch_size = patch_size
        self.embed_dim = embed_dim
        self.num_patches = (img_size[0] // patch_size) * (img_size[1] // patch_size)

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

        # Output heads for VAE
        self.fc_mu = nn.Linear(embed_dim, latent_dim)
        self.fc_logvar = nn.Linear(embed_dim, latent_dim)

        self._init_weights()

    def _init_weights(self):
        nn.init.normal_(self.cls_token, std=0.02)
        nn.init.normal_(self.pos_embed, std=0.02)

    def forward(self, x):
        # Patch embedding
        x = self.to_patch_embedding(x)  # (B, D, H/P, W/P)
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
        x = x.mean(dim = 1) if self.pool == 'mean' else x[:, 0]

        mu = self.fc_mu(x)
        logvar = self.fc_logvar(x)
        return mu, logvar


class Decoder(nn.Module):
    def __init__(self, output_channels, latent_dim, feat_h, feat_w):
        super(Decoder, self).__init__()
        self.feat_h = feat_h
        self.feat_w = feat_w
        self.flat_dim = 128 * feat_h * feat_w

        self.fc = nn.Linear(latent_dim, self.flat_dim)
        self.conv1 = nn.ConvTranspose2d(128, 64, kernel_size=3, stride=2, padding=1, output_padding=1)
        self.conv2 = nn.ConvTranspose2d(64, 32, kernel_size=3, stride=2, padding=1, output_padding=1)
        self.conv3 = nn.ConvTranspose2d(32, output_channels, kernel_size=3, stride=2, padding=1, output_padding=1)

    def forward(self, z):
        x = self.fc(z)
        x = x.view(-1, 128, self.feat_h, self.feat_w)
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = torch.sigmoid(self.conv3(x))
        return x


class RegressionHead(nn.Module):
    def __init__(self, latent_dim, output_dim=1):
        super(RegressionHead, self).__init__()
        self.fc1 = nn.Linear(latent_dim, 128)
        self.fc2 = nn.Linear(128, 32)
        self.fc3 = nn.Linear(32, output_dim)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.fc3(x)


class ViT(nn.Module):
    def __init__(self, input_channels=1, latent_dim=32, output_dim=1,
                 W=48, H=64, patch_size=4, embed_dim=256, num_heads=8, num_layers=6, activate_decoder=True):
        super(ViT, self).__init__()
        self.latent_dim = latent_dim
        self.activate_decoder = activate_decoder
        # ConvNeXtV2 Encoder
        # print("Using ConvNeXtV2 Encoder")
        depths=[2, 2, 6, 2]
        dims=[64, 128, 256, 512]
        self.encoder = ConvNeXtV2Encoder(
            depths=depths, 
            H=H,
            W=W,
            dims=dims,
            in_chans=input_channels,
            num_classes=0,
            latent_dim=latent_dim
        )
        # Decoder
        def conv_out_size(size):
            return (size + 2 * 1 - 3) // 2 + 1  # kernel=3, stride=2, padding=1

        h, w = H, W
        for _ in range(3):
            h, w = conv_out_size(h), conv_out_size(w)
        self.decoder = Decoder(input_channels, latent_dim, h, w)

        # Regression head
        self.regression_head = RegressionHead(latent_dim, output_dim)

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def forward(self, x):
        mu, logvar = self.encoder(x)
        z = self.reparameterize(mu, logvar)
        recon_x = None
        if self.activate_decoder:
            recon_x = self.decoder(z)
        pred_y = self.regression_head(mu)  # use mu is more stable
        return recon_x, pred_y, mu, logvar