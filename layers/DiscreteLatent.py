import torch
import torch.nn as nn
import torch.nn.functional as F


class VectorQuantizerEMA(nn.Module):
    def __init__(self, K, embed_dim, latent_dim, commitment_cost, decay=0.99, epsilon=1e-5):
        super().__init__()
        self.K = K
        self.embed_dim = embed_dim
        self.latent_dim = latent_dim
        self.commitment_cost = commitment_cost
        self.decay = decay
        self.epsilon = epsilon

        # 用于将输入特征映射到码本空间（如果 embed_dim != latent_dim）
        if embed_dim != latent_dim:
            self.proj = nn.Linear(embed_dim, latent_dim)
        else:
            self.proj = nn.Identity()

        # 初始化码本
        embedding = torch.randn(K, latent_dim)
        embedding = embedding / (latent_dim ** 0.5)  # 更好的初始化

        self.register_buffer('embedding', embedding)
        self.register_buffer('ema_cluster_size', torch.zeros(K))
        self.register_buffer('ema_w', embedding.clone())

    def forward(self, inputs):
        """
        inputs: [B, C, H, W], where C == embed_dim
        Returns:
            quantized: [B, latent_dim, H, W]
            loss: scalar
            perplexity: scalar
            encoding_indices: [B*H*W]
        """
        B, C, H, W = inputs.shape
        assert C == self.embed_dim, f"Input channel {C} != embed_dim {self.embed_dim}"

        # Flatten and project to latent space
        flat_inputs = inputs.permute(0, 2, 3, 1).contiguous().view(-1, C)  # [B*H*W, embed_dim]
        flat_inputs = self.proj(flat_inputs)  # [B*H*W, latent_dim]

        # Compute distances: (x - e)^2 = x^2 + e^2 - 2xe
        distances = (
            torch.sum(flat_inputs ** 2, dim=1, keepdim=True)
            + torch.sum(self.embedding ** 2, dim=1)
            - 2 * torch.matmul(flat_inputs, self.embedding.t())
        )  # [B*H*W, K]

        # Encoding
        encoding_indices = torch.argmin(distances, dim=1)  # [B*H*W]
        encodings = F.one_hot(encoding_indices, self.K).float()  # [B*H*W, K]

        # Quantize
        quantized = torch.matmul(encodings, self.embedding)  # [B*H*W, latent_dim]
        quantized = quantized.view(B, H, W, self.latent_dim).permute(0, 3, 1, 2).contiguous()  # [B, latent_dim, H, W]

        # Compute loss (commitment loss only — codebook is updated via EMA)
        e_latent_loss = F.mse_loss(quantized.detach(), flat_inputs.view(B, H, W, self.latent_dim).permute(0, 3, 1, 2).contiguous())
        loss = self.commitment_cost * e_latent_loss

        # Straight-through estimator: quantized has same value but gradient from flat_inputs
        quantized = flat_inputs.view(B, H, W, self.latent_dim).permute(0, 3, 1, 2).contiguous() + (quantized - flat_inputs.view(B, H, W, self.latent_dim).permute(0, 3, 1, 2).contiguous()).detach()

        # Update codebook via EMA (only in training mode)
        if self.training:
            # Update cluster size
            encoding_sum = encodings.sum(0)  # [K]
            self.ema_cluster_size = self.decay * self.ema_cluster_size + (1 - self.decay) * encoding_sum

            # Update embedding weights
            dw = torch.matmul(encodings.t(), flat_inputs)  # [K, latent_dim]
            self.ema_w = self.decay * self.ema_w + (1 - self.decay) * dw

            # Normalize
            n = self.ema_cluster_size.sum()
            cluster_size = (self.ema_cluster_size + self.epsilon) / (n + self.K * self.epsilon) * n
            self.embedding.data = self.ema_w / cluster_size.unsqueeze(1)

        # Perplexity
        avg_probs = torch.mean(encodings, dim=0)
        perplexity = torch.exp(-torch.sum(avg_probs * torch.log(avg_probs + 1e-10)))

        return quantized, loss, perplexity, encoding_indices