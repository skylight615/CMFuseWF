import torch
import torch.nn as nn
import torch.nn.functional as F
from ..layers.ViTEncoder import SpatialEncoder
from ..layers.CNNDecoder import Decoder
from ..layers.LatentMLP import LatentMLP
from ..layers.MOE import EventMoE


class CMFuseWF_EAE(nn.Module):
    """CMFuseWF-EAE（源仓库 CMFuseWFV2 定版）：CMFuseWF + 异常事件感知。

    在 CMFuseWF（V1）基础上新增：
    1. event_head：与回归分支共享 encoder 表征的二分类事件判定头
    2. EventMoE：回归头拆为通用专家组 + 异常事件专家组，各自独立门控与负载均衡
    3. 概率融合：pred = (1-w)·y1 + w·y2，训练时 teacher forcing（w=真实标签），
       推理时 w 由事件概率 p 与阈值决定（blend: p≥thr 时 w=p 否则 0 / hard: 超阈值 w=1）
    """
    def __init__(self, input_channels=1, latent_dim=32, history_window=96, output_dim=1, channel_order=[],
                 W=48, H=64, patch_size=4, embed_dim=256, temporal_dim=64, temporal_patch_size=8, temporal_layers=2,
                 num_heads=8, num_layers=6, activate_decoder=True, use_cap=True,
                 num_general_experts=4, top_k_general=3, num_anomaly_experts=2, top_k_anomaly=1,
                 event_threshold=0.5, fusion_mode='blend', event_loss_weight=1.0, event_pos_weight=None,
                 delta_fusion=False, detach_event_head=False, y1_aux_weight=1.0,
                 event_head_on_latent=False):
        super(CMFuseWF_EAE, self).__init__()
        self.input_channels = input_channels
        self.latent_dim = latent_dim
        self.activate_decoder = activate_decoder
        self.use_cap = use_cap
        # 结构实验开关（定版默认关闭 = 与历史行为完全一致）
        self.delta_fusion = delta_fusion          # P1: y2 = y1 + Δ，异常专家输出改解释为修正量（已证伪，保持 False）
        self.detach_event_head = detach_event_head  # P3: BCE 梯度不回传共享 encoder
        # 表征对齐开关：事件头输入改为与 MoE 路由一致的 mu+logvar (latent_dim)，默认关闭保持历史行为
        self.event_head_on_latent = event_head_on_latent
        if not use_cap:
            self.input_channels -= 1  # 如果不使用 CAP，则减少一个输入通道
        # 异常事件融合相关（trainer 会从模型实例上读取损失权重）
        self.event_threshold = event_threshold
        self.fusion_mode = fusion_mode
        self.event_loss_weight = event_loss_weight
        self.event_pos_weight = event_pos_weight
        self.y1_aux_weight = y1_aux_weight  # 消融A2: 0=去掉全样本 L1(y1) 辅助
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
        # 异常事件判定头：与回归分支共享 encoder 表征，二分类 logit
        # 输入随 event_head_on_latent 切换：feat(embed_dim) 或 mu+logvar(latent_dim，与 MoE 路由一致)
        head_in = latent_dim if event_head_on_latent else embed_dim
        self.event_head = nn.Sequential(
            nn.Linear(head_in, head_in // 2),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(head_in // 2, 1),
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

        # Regression head: 通用专家组 + 异常事件专家组，输入统一用 mu+logvar（与 V1 一致）
        self.regression_head = EventMoE(
            latent_dim=latent_dim,
            num_general_experts=num_general_experts,
            top_k_general=top_k_general,
            num_anomaly_experts=num_anomaly_experts,
            top_k_anomaly=top_k_anomaly,
        )

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def _fusion_weight(self, event_logit, event):
        """计算 y1/y2 融合权重 w，pred = (1-w)*y1 + w*y2。

        训练且给定真实事件标签时用 teacher forcing（梯度按 regime 分流到对应专家组）；
        否则用预测概率 p 过阈值：blend 模式 w=p，hard 模式 w=1。
        """
        if self.training and event is not None:
            return event.view(-1, 1).float()
        p = torch.sigmoid(event_logit).view(-1, 1)
        if self.fusion_mode == 'blend':
            return torch.where(p >= self.event_threshold, p, torch.zeros_like(p))
        # hard: 超阈值直接用 y2
        return (p >= self.event_threshold).float()

    def forward(self, xh, yh, x, event=None):
        feat = self.spatial_encoder(xh, yh, x)
        recon_x = None
        mu, logvar = None, None
        if self.activate_decoder:
            mu, logvar = self.latent_mlp(feat)
            z = self.reparameterize(mu, logvar)
            recon_x = self.decoder(z)
            h = mu + logvar  # 与 V1 一致：确定性统计量进回归头
        else:
            h = self.latent_mlp(feat)
        # 事件头输入与 MoE 路由对齐(event_head_on_latent)：事件概率与专家路由共享同一表征
        ev_in = h if self.event_head_on_latent else feat
        event_logit = self.event_head(ev_in.detach() if self.detach_event_head else ev_in).squeeze(-1)  # (B,)
        y1, y2, gates1, gates2, lb_loss = self.regression_head(h)
        if self.delta_fusion:
            y2 = y1 + y2  # P1 残差修正：异常专家只学 Δ，w=0 时 pred 严格等于 y1，误触发代价有界
        w = self._fusion_weight(event_logit, event)
        pred_y = (1 - w) * y1 + w * y2
        return recon_x, pred_y, event_logit, y1, y2, mu, logvar, (gates1, gates2), lb_loss
