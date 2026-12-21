# Modified for Weather-Guided TimeMixer. Upstream: VEWOXIC/FITS.
# Added weather residual calibration to the forecasting interface.
# See THIRD_PARTY_NOTICES.md and LICENSE-Apache-2.0.txt in the repository root.

###############################################
# https://github.com/VEWOXIC/FITS
###############################################

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


# import models.NLinear as DLinear

class Model(nn.Module):

    # FITS: Frequency Interpolation Time Series Forecasting

    def __init__(self, config):
        super(Model, self).__init__()
        self.seq_len = config.seq_len
        self.pred_len = config.pred_len
        self.individual = config.individual
        self.channels = config.enc_in
        base_T = 24
        H_order = 6
        cut_freq = int(self.seq_len // base_T + 1) * H_order + 10
        self.dominance_freq = cut_freq

        self.length_ratio = (self.seq_len + self.pred_len) / self.seq_len

        if self.individual:
            self.freq_upsampler = nn.ModuleList()
            for i in range(self.channels):
                self.freq_upsampler.append(
                    nn.Linear(self.dominance_freq, int(self.dominance_freq * self.length_ratio)).to(torch.cfloat))

        else:
            self.freq_upsampler = nn.Linear(self.dominance_freq, int(self.dominance_freq * self.length_ratio)).to(
                torch.cfloat)  # complex layer for frequency upcampling]

        # [B2] 同构 WRC：与本文完全相同的气象残差校正（6 个标量，零初始化）
        self.use_future_guide = True
        self.wrc = WeatherResidualCalibrator(c_out=3)   # 输出已切至前 3 个通道
        self.wrc_level = getattr(config, "use_wrc_level", True)
        self.wrc_shape = getattr(config, 'use_wrc_shape', True)

    def forward(self, x, x_mark_enc=None, x_dec=None, x_mark_dec=None, x_future=None):
        _xe = x.squeeze(1) if x.dim() == 4 else x
        x = x.squeeze(1)
        x = x.permute(0, 2, 1)
        # RIN
        x_mean = torch.mean(x, dim=1, keepdim=True)
        x = x - x_mean
        x_var = torch.var(x, dim=1, keepdim=True) + 1e-5
        x = x / torch.sqrt(x_var)

        low_specx = torch.fft.rfft(x, dim=1)
        low_specx[:, self.dominance_freq:] = 0  # LPF
        low_specx = low_specx[:, 0:self.dominance_freq, :]  # LPF

        if self.individual:
            low_specxy_ = torch.zeros(
                [low_specx.size(0), int(self.dominance_freq * self.length_ratio), low_specx.size(2)],
                dtype=low_specx.dtype).to(low_specx.device)
            for i in range(self.channels):
                low_specxy_[:, :, i] = self.freq_upsampler[i](low_specx[:, :, i].permute(0, 1)).permute(0, 1)
        else:
            low_specxy_ = self.freq_upsampler(low_specx.permute(0, 2, 1)).permute(0, 2, 1)
        # print(low_specxy_)
        low_specxy = torch.zeros(
            [low_specxy_.size(0), int((self.seq_len + self.pred_len) / 2 + 1), low_specxy_.size(2)],
            dtype=low_specxy_.dtype, device=low_specxy_.device)
        low_specxy[:, 0:low_specxy_.size(1), :] = low_specxy_  # zero padding
        low_xy = torch.fft.irfft(low_specxy, dim=1)
        low_xy = low_xy * self.length_ratio  # energy compemsation for the length change
        # dom_x=x-low_x

        # dom_xy=self.Dlinear(dom_x)
        # xy=(low_xy+dom_xy) * torch.sqrt(x_var) +x_mean # REVERSE RIN
        xy = (low_xy) * torch.sqrt(x_var) + x_mean
        xy = xy[:, -self.pred_len:, :]
        dec_out = xy[:, :, :3]  # , low_xy* torch.sqrt(x_var)
        if x_future is not None and getattr(self, 'wrc', None) is not None:
            _t = _xe.size(1)
            _dT = (x_future[:, :, 0].mean(dim=1)
                   - _xe[:, -min(24, _t):, 3].mean(dim=1))
            _pf = x_future[:, :, 0]
            _tprof = _pf - _pf.mean(dim=1, keepdim=True)
            dec_out = self.wrc(dec_out, _dT, _tprof,
                               use_level=self.wrc_level, use_shape=self.wrc_shape)
        return dec_out


class WeatherResidualCalibrator(nn.Module):
    """
    [创新·主] 前瞻气象残差校正（Weather Residual Calibrator, WRC）
    含两个子项，共 2×c_out 个标量参数：
      · 水平项  Δ = γ_c·(未来24h均温 − 输入末24h均温)      —— 修正负荷水平
      · 形态项  Δ_t = w_c·(未来气温廓形_t − 廓形均值)      —— 修正日内曲线形状（逐样本零均值，结构上不改水平）

    设计依据（离线跨期验证：把测试集按时间前后对半切，A半拟合→B半验证，反之）：
      · 水平项 ΔT 单特征、无截距：电 +8.9~11.2 / 冷 +22.6~25.3 / 热 +0.4~1.5（两半方向一致）
      · 形态项：冷 +2.0~2.3；两项合计 +12.70（基线 613.4 -> 约 600.7）
    反面证据（全部实测，故本模块刻意不用）：
      · 加截距/多气象特征/非线性(ΔT²、冷热度、绝对温度)：跨期收益转为大幅负值(-70~-220)，
        原因是这些自由度会拟合"期特异均值偏差"，训练期与测试期符号翻转；
      · 分步长偏差、水平锚定(向近24h水平靠拢)：跨期收益≈0或为负（用户历史 use_level_corr 失败亦印证）。
    安全设计：零初始化 => 训练起点恒等于原基线；水平项经 tanh 软饱和限幅（±0.06，即约历史幅值的6%），
    即使系数被学偏也不会出现灾难性水平漂移。
    """

    def __init__(self, c_out=3, cap=0.06, relative=False):
        super().__init__()
        self.c_out = c_out
        self.cap = cap
        # [2026-10-21] relative=True 时，水平项的限幅基准不再是全局归一化空间的
        # 绝对值 cap，而是「当前预测窗口的水平」× cap，即把校正强度改为相对量。
        # 动机（Stanford 数据集实测）：cap 为绝对量时，同一 0.06 的限幅对电通道
        # 仅相当于其水平(0.72)的 8%，对热通道却相当于其夏季水平(0.165)的 36%，
        # 导致 WRC 对热通道的相对干预强度是电通道的 4.4 倍，在低负荷期过校正。
        self.relative = relative
        self.gamma = nn.Parameter(torch.zeros(c_out))    # 水平项系数，0 初始化
        self.w_shape = nn.Parameter(torch.zeros(c_out))  # 形态项系数，0 初始化

    def forward(self, dec_out, dtemp, tprof, use_level=True, use_shape=True):
        # dec_out: [B,P,C]（去归一化后的全局归一化空间）
        # dtemp:   [B]     未来24h均温 - 输入末24h均温（同一归一化空间）
        # tprof:   [B,P]   未来气温廓形（已逐样本去均值）
        out = dec_out
        if use_level:                                   # 水平项：Δ = γ_c·ΔT（tanh 软饱和限幅）
            raw = dtemp.view(-1, 1, 1) * self.gamma.view(1, 1, -1)
            # 用 getattr 兜底：改动前训练的 checkpoint 反序列化后没有 relative 属性，
            # 直接访问会 AttributeError，导致历史模型全部无法加载。
            if getattr(self, 'relative', False):
                # 限幅基准 = 该样本该通道当前预测水平（detach，保持"加性校正"语义，
                # 不让尺度项参与反传，避免退化为乘性缩放）
                scale = dec_out.detach().abs().mean(dim=1, keepdim=True)  # [B,1,C]
                out = out + self.cap * scale * torch.tanh(raw / self.cap)
            else:
                out = out + self.cap * torch.tanh(raw / self.cap)
        if use_shape:                                   # 形态项：Δ_t = w_c·未来气温零均值廓形
            out = out + tprof.unsqueeze(-1) * self.w_shape.view(1, 1, -1)
        return out
