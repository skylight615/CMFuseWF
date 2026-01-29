import torch
import torch.nn as nn
import torch.nn.functional as F


class Encoder(nn.Module):
    def __init__(self, input_channels, latent_dim, input_height, input_width):
        super(Encoder, self).__init__()
        self.conv1 = nn.Conv2d(input_channels, 32, kernel_size=3, stride=2, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1)
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1)

        # 动态计算经过3次stride=2卷积后的特征图尺寸
        def conv2d_out_size(size, kernel_size=3, stride=2, padding=1):
            return (size + 2 * padding - kernel_size) // stride + 1

        h = input_height
        w = input_width
        for _ in range(3):
            h = conv2d_out_size(h)
            w = conv2d_out_size(w)

        self.feat_h = h
        self.feat_w = w
        self.flat_dim = 128 * h * w

        self.fc_mu = nn.Linear(self.flat_dim, latent_dim)
        self.fc_logvar = nn.Linear(self.flat_dim, latent_dim)

    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = F.relu(self.conv3(x))
        x = x.view(x.size(0), -1)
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
        # x = F.relu(self.conv3(x))
        x = torch.sigmoid(self.conv3(x))  # 假设输入图像归一化到 [0,1]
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
        x = self.fc3(x)
        return x


class VAE(nn.Module):
    def __init__(self, input_channels=1, latent_dim=32, output_dim=1, H=64, W=64):
        super(VAE, self).__init__()
        # 先计算编码器输出的特征图尺寸
        def conv_out_size(size):
            return (size + 2 * 1 - 3) // 2 + 1  # kernel=3, stride=2, padding=1

        h, w = H, W
        for _ in range(3):
            h, w = conv_out_size(h), conv_out_size(w)

        self.encoder = Encoder(input_channels, latent_dim, W, H)
        self.decoder = Decoder(input_channels, latent_dim, h, w)
        self.regression_head = RegressionHead(latent_dim, output_dim)

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def forward(self, x):
        mu, logvar = self.encoder(x)
        z = self.reparameterize(mu, logvar)
        recon_x = self.decoder(z)
        pred_y = self.regression_head(mu)  # 使用 mu 更稳定
        return recon_x, pred_y, mu, logvar