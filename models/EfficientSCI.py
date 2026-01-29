from torch import nn 
import torch 
import torch.nn.functional as F
import einops
from einops.layers.torch import Rearrange
from einops import rearrange

class TimesAttention3D(nn.Module):
    def __init__(self, dim, num_heads, qkv_bias=False, qk_scale=None, attn_drop=0., proj_drop=0.):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = qk_scale or head_dim ** -0.5
      
        self.qkv = nn.Linear(dim, (dim//2) * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim//2, dim)
        self.proj_drop = nn.Dropout(proj_drop)
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x):
        B_, N, C = x.shape
        C = C//2
        qkv = self.qkv(x).reshape(B_, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]  

        q = q * self.scale
        attn = q @ k.transpose(-2, -1)

        attn = self.softmax(attn)
        attn = self.attn_drop(attn)
        x = (attn @ v).transpose(1, 2).reshape(B_, N, C)

        x = self.proj(x)
        x = self.proj_drop(x)
        return x
    
class FFN(nn.Module):
    def __init__(self,dim):
        super().__init__()
        self.p1 = nn.Sequential(
            nn.Conv3d(dim,dim*2,1),
            nn.LeakyReLU(inplace=True)
        )
        self.f1 = nn.Sequential(
            nn.Conv3d(dim,dim,3,1,1),
            nn.LeakyReLU(inplace=True)
        )
        self.f2 = nn.Sequential(
            nn.Conv3d(dim,dim,3,1,1),
            nn.LeakyReLU(inplace=True)
        )
        self.mlp = nn.Conv3d(dim*2,dim,1)
    def forward(self,x):
        x = self.p1(x)
        x1,x2 = torch.chunk(x,chunks=2,dim=1)
        f1_out = self.f1(x1)
        f2_out = self.f2(x2*F.gelu(f1_out))
        x = torch.cat([f1_out,f2_out],dim=1)
        out = self.mlp(F.leaky_relu(x))
        return out
    
class CFormerBlock(nn.Module):
    def __init__(self,dim):
        super().__init__()
        self.scb = nn.Sequential(
            nn.Conv3d(dim, dim, (1,3,3), padding=(0,1,1)),
            nn.LeakyReLU(inplace=True),
            nn.Conv3d(dim, dim, (1,3,3), padding=(0,1,1)),
        )
        self.tsab = TimesAttention3D(dim,num_heads=4)
        self.ffn = FFN(dim)

    def forward(self,x):
        _,_,_,h,w = x.shape
        scb_out = self.scb(x)
        tsab_in = einops.rearrange(x,"b c d h w->(b h w) d c")
        tsab_out = self.tsab(tsab_in)
        tsab_out = einops.rearrange(tsab_out,"(b h w) d c->b c d h w",h =h,w=w)
        ffn_in = scb_out+tsab_out+x
        ffn_out = self.ffn(ffn_in)+ffn_in
        return ffn_out

class ResDNetBlock(nn.Module):
    def __init__(self,dim,group_num):
        super().__init__()
        self.cformer_list = nn.ModuleList()
        self.group_num = group_num
        group_dim = dim//group_num
        for i in range(group_num):
            self.cformer_list.append(CFormerBlock(group_dim))
            
        self.last_conv = nn.Conv3d(dim,dim,1)

    def forward(self, x):
        input_list = torch.chunk(x,chunks=self.group_num,dim=1)
        cf_in = input_list[0]
        out_list = []
        cf_out = self.cformer_list[0](cf_in)
        out_list.append(cf_out)
        for i in range(1,self.group_num):
            cf_in = input_list[i]
            cf_out = self.cformer_list[i](cf_in+cf_out)
            out_list.append(cf_out)
        out = torch.cat(out_list,dim=1)
        out = self.last_conv(out)
        out = x + out
        return out

class StageBlock(nn.Module):
    def __init__(self, dim, depth=2):
        super().__init__()
        self.blocks = nn.ModuleList()
        group_num=dim//16
        for i in range(depth):
            self.blocks.append(
                ResDNetBlock(dim,group_num=group_num)
            )

    def forward(self, x):
        for block in self.blocks:
            x = block(x)
        out = x 
        return out

class PowerDecoder(nn.Module):
    def __init__(self, in_channels, base_channels=128, pool_hw=4):
        super().__init__()
        self.pool_hw = pool_hw

        # CNN: 真正压缩 H,W 的结构（stride=2）
        self.spatial_down = nn.Sequential(
            nn.Conv3d(in_channels, base_channels, kernel_size=3, stride=(1,2,2), padding=1),
            nn.LeakyReLU(inplace=True),

            nn.Conv3d(base_channels, base_channels, kernel_size=3, stride=(1,2,2), padding=1),
            nn.LeakyReLU(inplace=True),

            nn.Conv3d(base_channels, base_channels, kernel_size=3, stride=1, padding=1),
            nn.LeakyReLU(inplace=True),
        )

        # 最终池化到 4×4（而不是 1×1）
        self.pool = nn.AdaptiveAvgPool3d((None, pool_hw, pool_hw))

        # 每帧功率预测
        self.mlp = nn.Sequential(
            nn.Linear(base_channels * pool_hw * pool_hw, base_channels),
            nn.LeakyReLU(inplace=True),
            nn.Linear(base_channels, 1)
        )

    def forward(self, x):
        """
        x: [B, C, T, H, W]
        """
        x = self.spatial_down(x)        # → [B, base, T, H/4, W/4]
        x = self.pool(x)                # → [B, base, T, 4, 4]

        x = rearrange(x, 'b c t h w -> b t (c h w)')   # → [B, T, base*16]
        power = self.mlp(x)                            # → [B, T, 1]

        return power.squeeze(-1)                       # → [B, T]

class EfficientSCI(nn.Module):
    def __init__(self,input_channels, history_window, H, W, dim=64,stage_num=1,depth_num=[2,1]):
        super().__init__()
        self.color_ch = input_channels
        # self.conv_first = nn.Sequential(
        #     nn.Conv3d(input_channels, dim, kernel_size=3, stride=1,padding=1),
        #     nn.LeakyReLU(inplace=True),
        #     nn.Conv3d(dim, dim*2, kernel_size=(1,3,3), stride=(1,2,2),padding=(0,1,1)),
        #     nn.LeakyReLU(inplace=True),
        # )
        self.token_gen = nn.Linear(input_channels, dim)
        self.encoder = nn.ModuleList()
        for i in range(stage_num):
            self.encoder.append(
                nn.ModuleList([
                    StageBlock(
                        dim=dim, depth=depth_num[i]),
                    nn.Sequential(
                        nn.Conv3d(dim,dim,kernel_size=(1,3,3), stride=1,padding=(0,1,1)),
                        nn.LeakyReLU(inplace=True)
                    )
                                  
                ])
            )

        self.bottleneck = StageBlock(dim=dim,depth=depth_num[-1])

        self.decoder = PowerDecoder(in_channels=dim,base_channels=dim//2,pool_hw=4)
    
    def forward(self, x):
        x = x[0] # input x: [B, T, C, H, W]
        x = einops.rearrange(x, 'b t c h w -> b h w t c')
        x = self.token_gen(x)
        x = einops.rearrange(x, 'b h w t c -> b c t h w')

        fea_list = []
        for stage_block, Downsample in self.encoder:
            x = stage_block(x)
            fea_list.append(x)
            x = Downsample(x)
        x = self.bottleneck(x) # [B, C, T, H/4, W/4]
        y = self.decoder(x) # [B, T]
        return y