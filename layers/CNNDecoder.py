import torch
import torch.nn as nn
import torch.nn.functional as F

class Decoder(nn.Module):
    """保留你原有的 CNN 解码器，因其更适合图像重建"""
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
        x = torch.sigmoid(self.conv3(x))  # 假设输入归一化到 [0,1]
        return x
    

class VQDecoder(nn.Module):
    def __init__(self, output_channels, embed_dim, patch_size):
        """
        自适应解码器，上采样倍数 = patch_size（必须为 2 的幂，如 4, 8, 16）
        
        Args:
            output_channels: 原图通道数（如 3）
            embed_dim: 输入 z 的通道数
            patch_size: ViT 的 patch size（如 16）
        """
        super().__init__()
        self.patch_size = patch_size
        assert patch_size >= 1 and (patch_size & (patch_size - 1)) == 0, \
            f"patch_size must be power of 2, got {patch_size}"

        num_upsample_layers = patch_size.bit_length() - 1  # e.g., 16 -> 4 layers, 4 -> 2 layers

        layers = []
        in_ch = embed_dim
        for i in range(num_upsample_layers):
            out_ch = max(embed_dim // (2 ** (i + 2)), output_channels)
            if i == num_upsample_layers - 1:
                out_ch = output_channels

            layers.append(nn.ConvTranspose2d(
                in_ch, out_ch,
                kernel_size=3,
                stride=2,
                padding=1,
                output_padding=1
            ))
            if i < num_upsample_layers - 1:
                layers.append(nn.ReLU(inplace=True))
            else:
                layers.append(nn.Sigmoid())  # 假设输入图像 ∈ [0,1]

            in_ch = out_ch

        self.decoder = nn.Sequential(*layers)

    def forward(self, z):
        """
        z: [B, C, H_z, W_z]  where H_z = H0 // patch_size, etc.
        returns: [B, output_channels, H0, W0]
        """
        return self.decoder(z)