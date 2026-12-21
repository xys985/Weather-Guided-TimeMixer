"""S-Mamba 基线（纯 PyTorch 实现，不依赖 mamba-ssm / causal-conv1d）。

参考 Wang et al., "S-Mamba: Latent State Space Models for Time Series Forecasting"
(ICLR 2025) 的主体设计：
  1) 沿时间轴做线性嵌入，把每个变量映射为一个 token（变量即序列，长度 N=12）；
  2) 在变量维度上做双向选择性状态空间扫描（前向 + 反向）；
  3) 每个 token 直接回归其未来 pred_len 步。

与官方实现的差异：选择性扫描用显式递推（变量数仅 12，循环代价可忽略），
未使用 CUDA 融合核；卷积核长度、扩张系数、层数与原文一致。
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class SSM(nn.Module):
    """单个方向的选择性状态空间扫描（S6），沿 token 维递推。"""

    def __init__(self, d_inner, d_state=16, d_conv=4, dt_rank=None):
        super().__init__()
        self.d_inner = d_inner
        self.d_state = d_state
        self.dt_rank = dt_rank or max(1, math.ceil(d_inner / 16))

        self.in_proj = nn.Linear(d_inner, d_inner * 2, bias=False)
        self.conv1d = nn.Conv1d(d_inner, d_inner, kernel_size=d_conv,
                                groups=d_inner, padding=d_conv - 1, bias=True)
        self.x_proj = nn.Linear(d_inner, self.dt_rank + 2 * d_state, bias=False)
        self.dt_proj = nn.Linear(self.dt_rank, d_inner, bias=True)

        A = torch.arange(1, d_state + 1, dtype=torch.float32).repeat(d_inner, 1)
        self.A_log = nn.Parameter(torch.log(A))
        self.D = nn.Parameter(torch.ones(d_inner))
        self.out_proj = nn.Linear(d_inner, d_inner, bias=False)

        # dt 初始化：使 softplus(dt_bias) 落在 (0.001, 0.1)
        dt_init = torch.exp(torch.rand(d_inner) * (math.log(0.1) - math.log(0.001)) + math.log(0.001))
        with torch.no_grad():
            self.dt_proj.bias.copy_(dt_init + torch.log(-torch.expm1(-dt_init)))
            nn.init.uniform_(self.dt_proj.weight, -math.sqrt(1.0 / self.dt_rank),
                             math.sqrt(1.0 / self.dt_rank))

    def forward(self, x):
        """x: (B, S, d_inner) -> (B, S, d_inner)"""
        B, S, D = x.shape
        xz = self.in_proj(x)
        xin, gate = xz.chunk(2, dim=-1)              # 各 (B,S,D)

        # 深度可分离卷积（沿 token 维）
        y = self.conv1d(xin.transpose(1, 2))[:, :, :S].transpose(1, 2)
        y = F.silu(y)

        x_dbl = self.x_proj(y)                        # (B,S,dt_rank+2*d_state)
        dt, Bm, Cm = torch.split(x_dbl, [self.dt_rank, self.d_state, self.d_state], dim=-1)
        dt = F.softplus(self.dt_proj(dt))             # (B,S,D)
        A = -torch.exp(self.A_log)                    # (D,N)
        D_skip = self.D

        h = x.new_zeros(B, D, self.d_state)
        ys = []
        for t in range(S):
            dA = torch.exp(dt[:, t].unsqueeze(-1) * A)          # (B,D,N)
            dB = dt[:, t].unsqueeze(-1) * Bm[:, t].unsqueeze(1)  # (B,D,N)
            h = dA * h + dB * y[:, t].unsqueeze(-1)
            ys.append((h * Cm[:, t].unsqueeze(1)).sum(-1) + D_skip * y[:, t])
        out = torch.stack(ys, dim=1)
        return self.out_proj(out) * F.silu(gate)


class BiMambaBlock(nn.Module):
    def __init__(self, d_model, d_state=16, expand=2, dropout=0.1):
        super().__init__()
        d_inner = int(d_model * expand)
        self.norm1 = nn.LayerNorm(d_model)
        self.proj_in = nn.Linear(d_model, d_inner, bias=False)
        self.fwd = SSM(d_inner, d_state)
        self.bwd = SSM(d_inner, d_state)
        self.merge = nn.Linear(d_inner, d_model, bias=False)
        self.drop = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 2), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model))

    def forward(self, x):
        h = self.proj_in(self.norm1(x))          # (B,S,d_inner)
        y = self.merge(self.fwd(h) + self.bwd(h.flip(1)).flip(1))
        x = x + self.drop(y)
        return x + self.drop(self.ffn(self.norm2(x)))


class S_Mamba(nn.Module):
    def __init__(self, configs):
        super().__init__()
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.enc_in = configs.enc_in
        self.c_out = getattr(configs, 'c_out', 3)
        d_model = getattr(configs, 'd_model', 64)
        d_state = getattr(configs, 'd_state', 16)
        e_layers = getattr(configs, 'e_layers', 2)
        dropout = getattr(configs, 'dropout', 0.1)

        self.embed = nn.Linear(self.seq_len, d_model)
        self.blocks = nn.ModuleList([BiMambaBlock(d_model, d_state, 2, dropout)
                                     for _ in range(e_layers)])
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, self.pred_len)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, x_mark_enc=None, x_dec=None, x_mark_dec=None):
        # train.py 传入 (B, 1, N, L)；统一成 (B, N, L)，每个变量一个 token
        if x.dim() == 4:
            x = x.squeeze(1)
        # RevIN 风格实例归一化（沿时间轴，逐变量）
        mu = x.mean(dim=-1, keepdim=True)
        sd = x.std(dim=-1, keepdim=True).clamp_min(1e-5)
        z = (x - mu) / sd

        h = self.embed(z)                     # (B, N, d)
        h = self.drop(h)
        for blk in self.blocks:
            h = blk(h)
        h = self.norm(h)
        y = self.head(h)                      # (B, N, pred_len)

        # 反归一化：用输入段末端的统计量还原目标尺度
        y = y * sd + mu          # sd/mu 形状 (B,N,1)，沿 pred_len 广播
        y = y.permute(0, 2, 1)                # (B, pred_len, N)
        return y[:, :, :self.c_out]


# train.py 以 `Model` 为入口名
Model = S_Mamba
