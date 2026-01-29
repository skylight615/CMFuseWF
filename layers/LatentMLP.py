import torch
import torch.nn as nn

class LatentMLP(nn.Module):
    def __init__(self, embed_dim, latent_dim):
        super(LatentMLP, self).__init__()
        self.fc_mu = nn.Linear(embed_dim, latent_dim)
        self.fc_logvar = nn.Linear(embed_dim, latent_dim)

    def forward(self, x):
        mu = self.fc_mu(x)
        logvar = self.fc_logvar(x)
        return mu, logvar