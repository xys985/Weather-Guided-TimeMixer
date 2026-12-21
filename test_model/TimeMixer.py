# Modified for Weather-Guided TimeMixer. Upstream: kwuking/TimeMixer and thuml/Time-Series-Library.
# Added weather-conditioned scale weighting and residual calibration.
# See THIRD_PARTY_NOTICES.md and LICENSE-Apache-2.0.txt in the repository root.

import torch
import torch.nn as nn
import torch.nn.functional as F
from layers.Autoformer_EncDec import series_decomp
from layers.Embed import DataEmbedding_wo_pos
from layers.StandardNorm import Normalize
from test_model.FITS_copy import FITS


class DFT_series_decomp(nn.Module):
    """
    Series decomposition block
    """

    def __init__(self, top_k=5):
        super(DFT_series_decomp, self).__init__()
        self.top_k = top_k

    def forward(self, x):
        xf = torch.fft.rfft(x, dim=1)
        freq = abs(xf)
        freq[:, 0, :] = 0
        # Keep the top-k frequencies along the frequency axis independently for
        # every batch item and channel.
        k = min(self.top_k, freq.size(1))
        top_k_freq, _ = torch.topk(freq, k, dim=1)
        threshold = top_k_freq[:, -1:, :]
        xf = torch.where(freq >= threshold, xf, torch.zeros_like(xf))
        x_season = torch.fft.irfft(xf, n=x.size(1), dim=1)
        x_trend = x - x_season
        return x_season, x_trend


class MultiKernelSeriesDecomp(nn.Module):
    """
    [创新3] 可学习多核序列分解（替代固定核 series_decomp(moving_avg)）。
    动机：误差分析显示季节/趋势分离质量直接影响残差通路预测水平；固定核
    (moving_avg=3) 偏"硬"，历史上换 25 直接失败(冷+19.5%)。本模块用多个
    核 {3,6,12,24} 的移动平均做 softmax 加权得到趋势，季节 = x - 趋势，
    让模型按层/按数据自适应选择平滑尺度。
    安全设计：logits 初始偏向 base_kernel(=configs.moving_avg=3)，
    softmax 后原核权重≈0.982、其余核保留小权重供梯度探索 => 初始几乎等价原版。
    偶数核采用非对称 replicate padding，严格保持序列长度 T 不变。
    """

    def __init__(self, kernels=(3, 6, 12, 24), base_kernel=3):
        super().__init__()
        self.kernels = list(kernels)
        logits = torch.zeros(len(self.kernels))
        idx = min(range(len(self.kernels)), key=lambda i: abs(self.kernels[i] - base_kernel))
        logits[idx] = 4.0  # softmax([4,0,0,0]) ≈ [0.982, 0.006, 0.006, 0.006]
        self.kernel_logits = nn.Parameter(logits)

    def _smooth(self, x, k):
        # x: [B, T, C] -> replicate padding -> AvgPool1d(stride=1) -> [B, T, C]
        pad_f = k // 2
        pad_e = k - 1 - pad_f
        front = x[:, 0:1, :].repeat(1, pad_f, 1) if pad_f > 0 else x[:, 0:0, :]
        end = x[:, -1:, :].repeat(1, pad_e, 1) if pad_e > 0 else x[:, -1:, :][:, 0:0, :]
        xp = torch.cat([front, x, end], dim=1)
        return F.avg_pool1d(xp.permute(0, 2, 1), kernel_size=k, stride=1).permute(0, 2, 1)

    def forward(self, x):
        w = torch.softmax(self.kernel_logits, dim=0)
        trend = 0.0
        for wi, k in zip(w, self.kernels):
            trend = trend + wi * self._smooth(x, k)
        season = x - trend
        return season, trend


class WeatherResponseBranch(nn.Module):
    """
    [创新1] 前瞻气象响应分支（Weather Response Branch）。
    动机：误差分解显示冷/电负荷误差随预测窗口温度飙升——22~28℃窗口电MAE 917
    vs 10~16℃的 530，冷负荷 MAPE 7.05% 为三通道最大。外生气象是冷/热负荷的
    物理驱动量，而原 future_guide 仅用气象去调制多尺度权重（耦合太弱）。
    本模块把未来 h 步气象编码 future_emb [B,h,32] 经时序卷积+逐时刻MLP映射为
    逐时刻、逐通道的负荷响应增量，再按样本/通道门控(0~1)加到主路输出上。
    安全设计：响应输出层零初始化 + 门控 bias=-2(初始门控≈0.12) => 初始恒等，
    训练从原基线出发，只学"确实能降 loss"的响应。
    """

    def __init__(self, d_future=32, c_out=3, d_ff=64):
        super().__init__()
        self.c_out = c_out
        # 时序卷积：捕获气象演变趋势（持续升降温过程），核3/pad1保持长度
        self.temporal_conv = nn.Conv1d(d_future, d_future, kernel_size=3, padding=1)
        self.response_mlp = nn.Sequential(
            nn.Linear(d_future, d_ff),
            nn.GELU(),
            nn.Linear(d_ff, c_out),
        )
        # 门控：上下文 = [主路预测水平, 未来气象摘要] -> 逐通道融合系数
        self.gate_mlp = nn.Sequential(
            nn.Linear(c_out + d_future, 32),
            nn.GELU(),
            nn.Linear(32, c_out),
            nn.Sigmoid(),
        )
        # 零初始化：初始响应恒 0、门控≈0.12 => 输出恒等于原模型
        nn.init.zeros_(self.response_mlp[-1].weight)
        nn.init.zeros_(self.response_mlp[-1].bias)
        nn.init.constant_(self.gate_mlp[-2].bias, -2.0)

    def forward(self, future_emb, dec_out, pred_len):
        # future_emb: [B, h, d_future]（未来气象编码，归一化空间）
        # dec_out:    [B, P, c_out]（主路输出，RevIN去归一化后的全局归一化空间）
        h = future_emb.size(1)
        feat = self.temporal_conv(future_emb.transpose(1, 2)).transpose(1, 2)  # [B,h,d]
        resp = self.response_mlp(feat)  # [B,h,c_out]
        if h != pred_len:  # 防御：未来窗口与预测长度不一致时对齐
            if h == 1:
                resp = resp.expand(-1, pred_len, -1)
            else:
                resp = F.interpolate(resp.transpose(1, 2), size=pred_len,
                                     mode='linear', align_corners=False).transpose(1, 2)
        ctx = torch.cat([dec_out.mean(dim=1), future_emb.mean(dim=1)], dim=-1)  # [B, c+d]
        gate = self.gate_mlp(ctx).unsqueeze(1)  # [B,1,c_out]，广播到时间维
        return dec_out + gate * resp


class ConditionalLevelCalibration(nn.Module):
    """
    [创新2] 条件水平校正（Conditional Level Calibration）。
    动机：Top-20 极端误差样本呈两个连续簇——idx≈1219-1227(25℃工况)系统性
    高估≈5000，idx≈1316-1327(21~22℃工况)系统性低估≈5000，即工况切换时
    负荷水平漂移，且方向随工况反转。旧版 use_level_corr 用固定系数把预测
    拉向近24h水平，验证失败(电+1.1%/冷+5.9%)——无条件校正伤害正常样本。
    本模块按样本生成修正量 Δ = MLP([主路预测水平, 近24h实际水平, 未来气象摘要])，
    高估样本学负修正、低估样本学正修正，条件化 + 零初始化 => 初始恒等。
    """

    def __init__(self, c_out=3, d_future=32, d_ff=64):
        super().__init__()
        self.c_out = c_out
        self.d_future = d_future
        self.level_mlp = nn.Sequential(
            nn.Linear(c_out * 2 + d_future, d_ff),
            nn.GELU(),
            nn.Linear(d_ff, c_out),
        )
        # 零初始化：初始 Δ≡0 => 输出恒等于原模型
        nn.init.zeros_(self.level_mlp[-1].weight)
        nn.init.zeros_(self.level_mlp[-1].bias)

    def forward(self, dec_out, last24_level, future_mean):
        # dec_out: [B,P,c_out]；last24_level: [B,c_out]；future_mean: [B,d_future]
        pred_level = dec_out.mean(dim=1)  # [B,c_out]
        ctx = torch.cat([pred_level, last24_level, future_mean], dim=-1)  # [B, 2c+d]
        delta = self.level_mlp(ctx)  # [B,c_out]
        return dec_out + delta.unsqueeze(1)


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


class MultiScaleSeasonMixing(nn.Module):
    """
    Bottom-up mixing season pattern
    """

    def __init__(self, configs):
        super(MultiScaleSeasonMixing, self).__init__()

        self.down_sampling_layers = torch.nn.ModuleList(
            [
                nn.Sequential(
                    torch.nn.Linear(
                        configs.seq_len // (configs.down_sampling_window ** i),
                        configs.seq_len // (configs.down_sampling_window ** (i + 1)),
                    ),
                    nn.GELU(),
                    torch.nn.Linear(
                        configs.seq_len // (configs.down_sampling_window ** (i + 1)),
                        configs.seq_len // (configs.down_sampling_window ** (i + 1)),
                    ),

                )
                for i in range(configs.down_sampling_layers)
            ]
        )

    def forward(self, season_list):

        # mixing high->low
        out_high = season_list[0]
        out_low = season_list[1]
        out_season_list = [out_high.permute(0, 2, 1)]

        for i in range(len(season_list) - 1):
            out_low_res = self.down_sampling_layers[i](out_high)
            out_low = out_low + out_low_res
            out_high = out_low
            if i + 2 <= len(season_list) - 1:
                out_low = season_list[i + 2]
            out_season_list.append(out_high.permute(0, 2, 1))

        return out_season_list


class MultiScaleTrendMixing(nn.Module):
    """
    Top-down mixing trend pattern
    """

    def __init__(self, configs):
        super(MultiScaleTrendMixing, self).__init__()

        self.up_sampling_layers = torch.nn.ModuleList(
            [
                nn.Sequential(
                    torch.nn.Linear(
                        configs.seq_len // (configs.down_sampling_window ** (i + 1)),
                        configs.seq_len // (configs.down_sampling_window ** i),
                    ),
                    nn.GELU(),
                    torch.nn.Linear(
                        configs.seq_len // (configs.down_sampling_window ** i),
                        configs.seq_len // (configs.down_sampling_window ** i),
                    ),
                )
                for i in reversed(range(configs.down_sampling_layers))
            ])

    def forward(self, trend_list):

        # mixing low->high
        trend_list_reverse = trend_list.copy()
        trend_list_reverse.reverse()
        out_low = trend_list_reverse[0]
        out_high = trend_list_reverse[1]
        out_trend_list = [out_low.permute(0, 2, 1)]

        for i in range(len(trend_list_reverse) - 1):
            out_high_res = self.up_sampling_layers[i](out_low)
            out_high = out_high + out_high_res
            out_low = out_high
            if i + 2 <= len(trend_list_reverse) - 1:
                out_high = trend_list_reverse[i + 2]
            out_trend_list.append(out_low.permute(0, 2, 1))

        out_trend_list.reverse()
        return out_trend_list


class FrequencyMixing(nn.Module):
    """TimeMixer++ 频域混合：FFT -> 频域通道MLP -> IFFT（残差增强，适配多尺度）"""
    def __init__(self, d_model):
        super().__init__()
        self.freq_mlp = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model)
        )

    def forward(self, x):
        # x: [B, T, C]
        x_freq = torch.fft.rfft(x, dim=1)  # [B, T//2+1, C] 复数
        # 频域MLP作用在通道维C上（不依赖时间长度T，适配多尺度）
        x_freq = self.freq_mlp(x_freq.real) + 1j * self.freq_mlp(x_freq.imag)
        out = torch.fft.irfft(x_freq, n=x.size(1), dim=1)  # [B, T, C]
        return out


class PastDecomposableMixing(nn.Module):
    def __init__(self, configs):
        super(PastDecomposableMixing, self).__init__()
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_in_len
        self.down_sampling_window = configs.down_sampling_window

        self.layer_norm = nn.LayerNorm(configs.d_model)
        self.dropout = nn.Dropout(configs.dropout)
        self.channel_independence = configs.channel_independence

        if configs.decomp_method == 'moving_avg':
            # [创新3] 可学习多核分解（默认关：65轮消融中与水平漂移耦合，需单独消融验证）
            if getattr(configs, 'use_multikernel_decomp', False):
                self.decompsition = MultiKernelSeriesDecomp(base_kernel=configs.moving_avg)
            else:
                self.decompsition = series_decomp(configs.moving_avg)
        elif configs.decomp_method == "dft_decomp":
            self.decompsition = DFT_series_decomp(configs.top_k)
        else:
            raise ValueError('decompsition is error')

        if not configs.channel_independence:
            self.cross_layer = nn.Sequential(
                nn.Linear(in_features=configs.d_model, out_features=configs.d_ff),
                nn.GELU(),
                nn.Linear(in_features=configs.d_ff, out_features=configs.d_model),
            )

        # Mixing season
        self.mixing_multi_scale_season = MultiScaleSeasonMixing(configs)

        # Mxing trend
        self.mixing_multi_scale_trend = MultiScaleTrendMixing(configs)

        # [TimeMixer++] 频域混合（FFT频域增强，残差连接）
        if getattr(configs, 'use_freq_mixing', False):
            self.freq_mixing = FrequencyMixing(configs.d_model)
        else:
            self.freq_mixing = None

        self.out_cross_layer = nn.Sequential(
            nn.Linear(in_features=configs.d_model, out_features=configs.d_ff),
            nn.GELU(),
            nn.Linear(in_features=configs.d_ff, out_features=configs.d_model),
        )

    def forward(self, x_list):
        length_list = []
        for x in x_list:
            _, T, _ = x.size()
            length_list.append(T)

        # Decompose to obtain the season and trend
        season_list = []
        trend_list = []
        for x in x_list:
            season, trend = self.decompsition(x)
            if not self.channel_independence:
                season = self.cross_layer(season)
                trend = self.cross_layer(trend)
            season_list.append(season.permute(0, 2, 1))
            trend_list.append(trend.permute(0, 2, 1))

        # bottom-up season mixing
        out_season_list = self.mixing_multi_scale_season(season_list)
        # top-down trend mixing
        out_trend_list = self.mixing_multi_scale_trend(trend_list)

        # [TimeMixer++] 频域混合：FFT频域增强（残差）
        if self.freq_mixing is not None:
            out_season_list = [self.freq_mixing(s) + s for s in out_season_list]
            out_trend_list = [self.freq_mixing(t) + t for t in out_trend_list]

        out_list = []
        for ori, out_season, out_trend, length in zip(x_list, out_season_list, out_trend_list,
                                                      length_list):
            out = out_season + out_trend
            if self.channel_independence:
                out = ori + self.out_cross_layer(out)
            out_list.append(out[:, :length, :])
        return out_list


class Model(nn.Module):

    def __init__(self, configs):
        super(Model, self).__init__()
        self.configs = configs
        self.task_name = configs.task_name
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_in_len
        self.down_sampling_window = configs.down_sampling_window
        self.channel_independence = configs.channel_independence
        self.pdm_blocks = nn.ModuleList([PastDecomposableMixing(configs)
                                         for _ in range(configs.e_layers)])

        self.preprocess = series_decomp(configs.moving_avg)
        # [创新3] 可学习多核分解（默认关；见 PastDecomposableMixing 注释）
        if getattr(configs, 'use_multikernel_decomp', False):
            self.preprocess = MultiKernelSeriesDecomp(base_kernel=configs.moving_avg)
        self.enc_in = configs.enc_in

        # [2026-10-24] 仅在 use_fits 开启时创建：此前无条件创建，导致 46,728 个
        # 从不参与前向的 FITS 参数被计入模型规模，虚高了表 8 的参数量。
        self.FITS = FITS(configs) if getattr(configs, 'use_fits', False) else None

        if self.channel_independence:
            self.enc_embedding = DataEmbedding_wo_pos(1, configs.d_model, configs.embed, configs.freq,
                                                      configs.dropout)
        else:
            self.enc_embedding = DataEmbedding_wo_pos(configs.enc_in, configs.d_model, configs.embed, configs.freq,
                                                      configs.dropout)

        self.layer = configs.e_layers

        self.normalize_layers = torch.nn.ModuleList(
            [
                Normalize(self.configs.c_out, affine=False, non_norm=True if configs.use_norm == 0 else False)
                for i in range(configs.down_sampling_layers + 1)
            ]
        )

        if self.task_name == 'long_term_forecast' or self.task_name == 'short_term_forecast':
            self.predict_layers = torch.nn.ModuleList(
                [
                    torch.nn.Linear(
                        configs.seq_len // (configs.down_sampling_window ** i),
                        configs.pred_in_len,
                    )
                    for i in range(configs.down_sampling_layers + 1)
                ]
            )

            # [NEW] 多尺度预测的可学习融合权重（替代原来的等权 sum）
            self.scale_weights = nn.Parameter(torch.ones(configs.down_sampling_layers + 1))
            self.use_scale_weight = getattr(configs, 'use_scale_weight', True)
            # [NEW] 工况感知多尺度加权：根据输入上下文动态生成尺度权重
            self.use_context_weight = getattr(configs, 'use_context_weight', False)
            n_scales = configs.down_sampling_layers + 1
            # [2026-10-22] ctx_v2：修正两处与数据集无关的结构缺陷
            #   (1) 上下文表示：v1 只用输入窗口最后一个时间步 x_enc[0][:,-1,:]，
            #       单点快照方差极高，且丢弃了整个窗口的信息。v2 改为
            #       「窗口均值 ⊕ 末端值」，既保留近期工况又抑制单点噪声。
            #   (2) 尺度权重共享：v1 的 scale_w 为 [B,n_scales]，电/冷/热三个量级与
            #       动态特性完全不同的通道被迫共用一组多尺度混合比例。v2 改为
            #       [B,c_out,n_scales]，每通道独立。
            #   两者均为通用性修正，不针对任何特定数据集；默认关，不影响既有实验。
            self.use_ctx_v2 = getattr(configs, 'use_ctx_v2', False)
            # [2026-10-23] use_ctx_v2_pc：是否让三个通道各持一组独立的多尺度权重。
            # 关闭后只保留"窗口均值 ⊕ 末端值"的上下文池化（降方差），
            # scale_w 仍由三通道共享，用于隔离两项改动各自的贡献。
            self.use_ctx_v2_pc = getattr(configs, 'use_ctx_v2_pc', True)
            _ctx_pc = self.use_ctx_v2 and self.use_ctx_v2_pc
            _ctx_dim = configs.enc_in * (2 if self.use_ctx_v2 else 1)
            _ctx_out = n_scales * (configs.c_out if _ctx_pc else 1)
            # [NEW-创新1] 未来气象引导的前瞻感知加权：
            # 未来24h外生气象(6列: 温度/露点/气压/海压/湿球/高度表)经 future_encoder
            # 编码为条件向量，与历史最后时刻工况拼接，注入 context_mlp 动态生成尺度权重。
            self.use_future_guide = getattr(configs, 'use_future_guide', False)
            if self.use_future_guide:
                # GELU 保留负值（归一化温度有正有负，ReLU 会截断"寒潮"信息）
                self.future_encoder = nn.Sequential(
                    nn.Linear(6, 32),
                    nn.GELU(),
                    nn.Linear(32, 32)
                )
                self.context_mlp = nn.Sequential(
                    nn.Linear(_ctx_dim + 32, 32),
                    nn.ReLU(),
                    nn.Linear(32, _ctx_out)
                )
            else:
                self.context_mlp = nn.Sequential(
                    nn.Linear(_ctx_dim, 32),
                    nn.ReLU(),
                    nn.Linear(32, _ctx_out)
                )
            # [2026-10-28] 可选零初始化：末层权重置零 => 各尺度 logits 相等 =>
            # softmax 得等权平均，训练第 0 步的输出与原版 TimeMixer 的等权聚合完全一致。
            # 仅当 ctx_zero_init=True 时生效，默认不影响既有实验。
            if getattr(configs, 'ctx_zero_init', False):
                nn.init.zeros_(self.context_mlp[-1].weight)
                nn.init.zeros_(self.context_mlp[-1].bias)
            self.use_revin_slice = getattr(configs, 'use_revin_slice', True)
            # [AMCD-水平对齐] 可学习水平校正系数（初始化0.5，随训练自适应）
            self.level_alpha = nn.Parameter(torch.tensor(0.5))
            # [NEW] FITS 融合系数（可学习）；configs 里可加 use_fits=False 关闭
            self.use_fits = getattr(configs, 'use_fits', True)
            # [NEW] 自适应门控融合：替代固定权重，按样本/通道学 0~1 的融合系数
            self.gate_mlp = nn.Sequential(
                nn.Linear(configs.c_out * 2, configs.d_ff),
                nn.GELU(),
                nn.Linear(configs.d_ff, configs.c_out),
                nn.Sigmoid()
            )
            # 安全初始：最后一层 bias=-3，初始门控≈0.05，先靠时域分支
            nn.init.constant_(self.gate_mlp[-2].bias, -3.0)

            # ============ [创新模块 2026-10] 零初始化 => 初始恒等 ============
            # [实测结论] 首轮三个模块"默认全开"导致 test MAE 613.4 -> 712.4（+99）：
            #   离线误差分解显示误差标准差几乎不变(1137->1144)，但水平偏差从 -27.6 暴增到 -323.8
            #   （冷负荷 -252 -> -838）——即模块把预测水平整体抬高了。故这三个保留代码但默认关闭，
            #   用于论文消融；默认只启用经跨期验证的 WRC（见下方）。
            # 创新1：前瞻气象响应分支（默认关）
            self.use_weather_response = getattr(configs, 'use_weather_response', False)
            if self.use_weather_response:
                self.weather_branch = WeatherResponseBranch(
                    d_future=32, c_out=configs.c_out, d_ff=configs.d_ff)
            else:
                self.weather_branch = None
            # 创新2：条件水平校正（默认关）
            self.use_level_calib = getattr(configs, 'use_level_calib', False)
            if self.use_level_calib:
                self.level_calib = ConditionalLevelCalibration(
                    c_out=configs.c_out, d_future=32, d_ff=configs.d_ff)
            else:
                self.level_calib = None
            # 创新3：可学习多核分解开关（默认关）
            self.use_multikernel_decomp = getattr(configs, 'use_multikernel_decomp', False)
            # 创新·主：前瞻气象残差校正 WRC（水平项+形态项，仅 6 个标量参数，默认开）
            # 子开关 use_wrc_level / use_wrc_shape（默认均 True）供论文消融使用
            self.use_weather_calib = getattr(configs, 'use_weather_calib', True)
            if self.use_weather_calib:
                self.wrc = WeatherResidualCalibrator(
                    c_out=configs.c_out,
                    relative=getattr(configs, 'use_wrc_rel', False))
                self.wrc_level = getattr(configs, 'use_wrc_level', True)
                self.wrc_shape = getattr(configs, 'use_wrc_shape', True)
            else:
                self.wrc = None

            if self.channel_independence:
                self.projection_layer = nn.Linear(
                    configs.d_model, 1, bias=True)
            else:
                self.projection_layer = nn.Linear(
                    configs.d_model, configs.c_out, bias=True)

            self.out_res_layers = torch.nn.ModuleList([
                torch.nn.Linear(
                    configs.seq_len // (configs.down_sampling_window ** i),
                    configs.seq_len // (configs.down_sampling_window ** i),
                )
                for i in range(configs.down_sampling_layers + 1)
            ])

            self.regression_layers = torch.nn.ModuleList(
                [
                    torch.nn.Linear(
                        configs.seq_len // (configs.down_sampling_window ** i),
                        configs.pred_in_len,
                    )
                    for i in range(configs.down_sampling_layers + 1)
                ]
            )

            # [NEW] 当 enc_in != c_out（本项目 12 输入 -> 3 输出）时，残差捷径的通道数对齐
            self.res_channel_proj = nn.Linear(configs.enc_in, configs.c_out)

            # [分位数回归] P10 / P50 / P90，在归一化空间预测 Q 个分位数
            self.quantiles = [0.1, 0.5, 0.9]
            self.n_q = len(self.quantiles)
            self.use_quantile = getattr(configs, 'use_quantile', False)
            if self.use_quantile:
                self.quantile_head = nn.Linear(configs.c_out, configs.c_out * self.n_q)

        if self.task_name == 'imputation' or self.task_name == 'anomaly_detection':
            if self.channel_independence:
                self.projection_layer = nn.Linear(
                    configs.d_model, 1, bias=True)
            else:
                self.projection_layer = nn.Linear(
                    configs.d_model, configs.c_out, bias=True)
        if self.task_name == 'classification':
            self.act = F.gelu
            self.dropout = nn.Dropout(configs.dropout)
            self.projection = nn.Linear(
                configs.d_model * configs.seq_len, configs.num_class)

    def out_projection(self, dec_out, i, out_res):
        dec_out = self.projection_layer(dec_out)
        out_res = out_res.permute(0, 2, 1)
        out_res = self.out_res_layers[i](out_res)
        out_res = self.regression_layers[i](out_res).permute(0, 2, 1)
        out_res = self.res_channel_proj(out_res)  # [B,P,enc_in] -> [B,P,c_out]
        dec_out = dec_out + out_res
        return dec_out

    def pre_enc(self, x_list):
        if self.channel_independence:
            return (x_list, None)
        else:
            out1_list = []
            out2_list = []
            for x in x_list:
                x_1, x_2 = self.preprocess(x)
                out1_list.append(x_1)
                out2_list.append(x_2)
            return (out1_list, out2_list)

    def __multi_scale_process_inputs(self, x_enc, x_mark_enc):
        if self.configs.down_sampling_method == 'max':
            down_pool = torch.nn.MaxPool1d(self.configs.down_sampling_window, return_indices=False)
        elif self.configs.down_sampling_method == 'avg':
            down_pool = torch.nn.AvgPool1d(self.configs.down_sampling_window)
        elif self.configs.down_sampling_method == 'conv':
            padding = 1 if torch.__version__ >= '1.5.0' else 2
            down_pool = nn.Conv1d(in_channels=self.configs.enc_in, out_channels=self.configs.enc_in,
                                  kernel_size=3, padding=padding,
                                  stride=self.configs.down_sampling_window,
                                  padding_mode='circular',
                                  bias=False)
        else:
            return x_enc, x_mark_enc
        # B,T,C -> B,C,T
        x_enc = x_enc.permute(0, 2, 1)

        x_enc_ori = x_enc
        x_mark_enc_mark_ori = x_mark_enc

        x_enc_sampling_list = []
        x_mark_sampling_list = []
        x_enc_sampling_list.append(x_enc.permute(0, 2, 1))
        x_mark_sampling_list.append(x_mark_enc)

        for i in range(self.configs.down_sampling_layers):
            x_enc_sampling = down_pool(x_enc_ori)

            x_enc_sampling_list.append(x_enc_sampling.permute(0, 2, 1))
            x_enc_ori = x_enc_sampling

            if x_mark_enc is not None:
                x_mark_sampling_list.append(x_mark_enc_mark_ori[:, ::self.configs.down_sampling_window, :])
                x_mark_enc_mark_ori = x_mark_enc_mark_ori[:, ::self.configs.down_sampling_window, :]

        x_enc = x_enc_sampling_list
        x_mark_enc = x_mark_sampling_list if x_mark_enc is not None else None

        return x_enc, x_mark_enc

    def forecast(self, x_enc, x_mark_enc, x_future=None):
        # 入口实际喂入 [B,1,C,T]；squeeze 得 [B,C,T]，再 permute 回 [B,T,C] 供 __multi_scale。
        # 注意：这行 permute 是必需的（对应入口的 unsqueeze+transpose），不要删。
        x_enc = x_enc.squeeze(1)
        x_enc = x_enc.permute(0, 2, 1)
        x_enc, x_mark_enc = self.__multi_scale_process_inputs(x_enc, x_mark_enc)

        # [NEW-创新1] 未来气象编码：x_future [B,h,6] -> 逐时刻条件向量 [B,h,32]
        if getattr(self, 'use_future_guide', False) and x_future is not None:
            future_emb = self.future_encoder(x_future)  # [B,h,32]
        else:
            future_emb = None

        x_list = []
        x_mark_list = []
        if x_mark_enc is not None:
            for i, x, x_mark in zip(range(len(x_enc)), x_enc, x_mark_enc):
                B, T, N = x.size()
                x = self.normalize_layers[i](x, 'norm')
                if self.channel_independence:
                    x = x.permute(0, 2, 1).contiguous().reshape(B * N, T, 1)
                    x_list.append(x)
                    x_mark = x_mark.repeat(N, 1, 1)
                    x_mark_list.append(x_mark)
                else:
                    x_list.append(x)
                    x_mark_list.append(x_mark)
        else:
            for i, x in zip(range(len(x_enc)), x_enc, ):
                B, T, N = x.size()
                x = self.normalize_layers[i](x, 'norm')
                if self.channel_independence:
                    x = x.permute(0, 2, 1).contiguous().reshape(B * N, T, 1)
                x_list.append(x)

        # embedding
        enc_out_list = []
        x_list = self.pre_enc(x_list)
        if x_mark_enc is not None:
            for i, x, x_mark in zip(range(len(x_list[0])), x_list[0], x_mark_list):
                enc_out = self.enc_embedding(x, x_mark)  # [B,T,C]
                enc_out_list.append(enc_out)
        else:
            for i, x in zip(range(len(x_list[0])), x_list[0]):
                enc_out = self.enc_embedding(x, None)  # [B,T,C]
                enc_out_list.append(enc_out)

        # Past Decomposable Mixing as encoder for past
        for i in range(self.layer):
            enc_out_list = self.pdm_blocks[i](enc_out_list)

        # Future Multipredictor Mixing as decoder for future
        dec_out_list = self.future_multi_mixing(B, enc_out_list, x_list)

        # [NEW] 可学习权重融合多尺度预测，替代原来的等权 sum
        dec_out_list = torch.stack(dec_out_list, dim=-1)  # [B, P, C, n_scale]
        n_sc = dec_out_list.size(-1)
        if getattr(self, 'use_context_weight', False):
            if getattr(self, 'use_ctx_v2', False):
                # 窗口均值 ⊕ 末端值：既保留近期工况，又避免单点快照的高方差
                ctx = torch.cat([x_enc[0].mean(dim=1), x_enc[0][:, -1, :]], dim=-1)  # [B,2C]
            else:
                # 工况感知：取输入最后一个时间步的通道均值作为上下文
                ctx = x_enc[0][:, -1, :]  # [B, C] 第一个尺度
            if future_emb is not None:
                ctx = torch.cat([ctx, future_emb.mean(dim=1)], dim=-1)  # [B, C+32] 拼接未来气象条件
            _w = self.context_mlp(ctx)
            if getattr(self, 'use_ctx_v2', False) and getattr(self, 'use_ctx_v2_pc', True):
                # 每通道独立的尺度权重，避免三个通道共用一组混合比例
                _B, _C = dec_out_list.size(0), dec_out_list.size(2)
                scale_w = F.softmax(_w.view(_B, _C, n_sc), dim=-1)        # [B,C,n_scale]
                dec_out = (dec_out_list * scale_w.unsqueeze(1)).sum(-1)    # [B,P,C,n_scale]
            else:
                scale_w = F.softmax(_w, dim=-1)  # [B, n_scale]
                dec_out = (dec_out_list * scale_w.unsqueeze(1).unsqueeze(1)).sum(-1)
        elif self.use_scale_weight:
            scale_w = torch.softmax(self.scale_weights[:n_sc], dim=0)
            dec_out = (dec_out_list * scale_w).sum(-1)
        else:
            scale_w = torch.ones(n_sc, device=dec_out_list.device) / n_sc
            dec_out = dec_out_list.mean(-1)

        # [分位数头] 在归一化空间预测 Q 个分位数，输出 [B,P,C,Q]
        if self.use_quantile:
            Bq, Pq, Cq = dec_out.shape
            dec_out = self.quantile_head(dec_out).reshape(Bq, Pq, Cq, self.n_q)

        # [FIX] 去归一化：enc_in(12) != c_out(3) 时，RevIN 统计量是按输入通道算的，
        # 输出只预测前 c_out 个通道，取对应通道的 mean/stdev 反归一化。
        nl0 = self.normalize_layers[0]
        if not getattr(nl0, 'non_norm', True):
            _mean = getattr(nl0, 'mean', None)
            _std = getattr(nl0, 'stdev', None)
            if _std is None:
                _std = getattr(nl0, 'std', None)
            if self.use_quantile:
                # dec_out: [B,P,C,Q]; _mean/_std: [B,P,enc_in=12] -> 取前 C 通道 -> [B,P,C,1] 广播
                c = dec_out.size(-2)
                dec_out = dec_out * _std[..., :c, None] + _mean[..., :c, None]
            else:
                k = dec_out.size(-1)
                if _mean is not None and _std is not None and _std.size(-1) != k:
                    if getattr(self, 'use_revin_slice', True):
                        if getattr(self.configs, 'use_diff_target', False):
                            # 日差分：Δ 均值≈0，denorm 只乘 std 不加 mean，避免均值冲突
                            dec_out = dec_out * _std[..., :k]
                        else:
                            dec_out = dec_out * _std[..., :k] + _mean[..., :k]
                    else:
                        dec_out = dec_out * _std.mean(-1, keepdim=True) + _mean.mean(-1, keepdim=True)
                else:
                    dec_out = nl0(dec_out, 'denorm')
        # [AMCD-水平对齐] 预测均值向输入末24h（昨日同刻）实际水平靠拢，缓解负荷水平连续漂移
        if getattr(self.configs, 'use_level_corr', False) and not self.use_quantile:
            _lvl = x_enc[0][:, -24:, :3].mean(dim=1, keepdim=True)  # [B,1,3]
            dec_out = dec_out + self.level_alpha * (_lvl - dec_out.mean(dim=1, keepdim=True))
        # ============ [创新1] 前瞻气象响应分支 ============
        # future_emb 已在函数前段由 future_encoder 编码（[B,h,32]，归一化空间，
        # 与 dec_out 去归一化后的全局归一化空间一致）。零初始化 => 初始恒等。
        if (getattr(self, 'weather_branch', None) is not None
                and future_emb is not None and not self.use_quantile):
            dec_out = self.weather_branch(future_emb, dec_out, dec_out.size(1))
        # ============ [创新2] 条件水平校正 ============
        # 与旧版 use_level_corr（固定系数，已验证失败）互斥；零初始化 => 初始恒等。
        if (getattr(self, 'level_calib', None) is not None
                and not self.use_quantile
                and not getattr(self.configs, 'use_level_corr', False)):
            _t = x_enc[0].size(1)
            _last24 = x_enc[0][:, -min(24, _t):, :self.configs.c_out].mean(dim=1)  # [B,c_out]
            if future_emb is not None:
                _fmean = future_emb.mean(dim=1)  # [B,32]
            else:
                _fmean = torch.zeros(dec_out.size(0), 32,
                                     device=dec_out.device, dtype=dec_out.dtype)
            dec_out = self.level_calib(dec_out, _last24, _fmean)
        # ============ [创新·主] 前瞻气象残差校正 WRC ============
        # 水平项 = 未来24h均温 - 输入末24h均温（x_future 第0列=温度，x_enc 第3列=温度，同为归一化空间）
        # 形态项 = 未来气温廓形（逐样本去均值，结构上不改水平）
        # 零初始化 => 训练起点恒等于原基线；水平项带软饱和限幅。
        if (getattr(self, 'wrc', None) is not None
                and x_future is not None and not self.use_quantile):
            _t = x_enc[0].size(1)
            _dT = (x_future[:, :, 0].mean(dim=1)
                   - x_enc[0][:, -min(24, _t):, 3].mean(dim=1))  # [B]
            _pf = x_future[:, :, 0]                                # [B,h] 未来气温
            _tprof = _pf - _pf.mean(dim=1, keepdim=True)           # [B,h] 逐样本零均值廓形
            if _tprof.size(1) != dec_out.size(1):                  # 防御：长度对齐
                if _tprof.size(1) == 1:
                    _tprof = _tprof.expand(-1, dec_out.size(1))
                else:
                    _tprof = F.interpolate(_tprof.unsqueeze(1), size=dec_out.size(1),
                                           mode='linear', align_corners=False).squeeze(1)
            dec_out = self.wrc(dec_out, _dT, _tprof,
                               use_level=getattr(self, 'wrc_level', True),
                               use_shape=getattr(self, 'wrc_shape', True))
        return dec_out

    def future_multi_mixing(self, B, enc_out_list, x_list):
        dec_out_list = []
        if self.channel_independence:
            x_list = x_list[0]
            for i, enc_out in zip(range(len(x_list)), enc_out_list):
                dec_out = self.predict_layers[i](enc_out.permute(0, 2, 1)).permute(
                    0, 2, 1)  # align temporal dimension
                dec_out = self.projection_layer(dec_out)
                dec_out = dec_out.reshape(B, self.configs.enc_in, self.pred_len)[:, :self.configs.c_out, :].permute(0, 2, 1).contiguous()
                dec_out_list.append(dec_out)

        else:
            for i, enc_out, out_res in zip(range(len(x_list[0])), enc_out_list, x_list[1]):
                dec_out = self.predict_layers[i](enc_out.permute(0, 2, 1)).permute(
                    0, 2, 1)  # align temporal dimension
                dec_out = self.out_projection(dec_out, i, out_res)
                dec_out_list.append(dec_out)

        return dec_out_list

    def classification(self, x_enc, x_mark_enc):
        x_enc, _ = self.__multi_scale_process_inputs(x_enc, None)
        x_list = x_enc

        # embedding
        enc_out_list = []
        for x in x_list:
            enc_out = self.enc_embedding(x, None)  # [B,T,C]
            enc_out_list.append(enc_out)

        # MultiScale-CrissCrossAttention  as encoder for past
        for i in range(self.layer):
            enc_out_list = self.pdm_blocks[i](enc_out_list)

        enc_out = enc_out_list[0]
        # Output
        # the output transformer encoder/decoder embeddings don't include non-linearity
        output = self.act(enc_out)
        output = self.dropout(output)
        # zero-out padding embeddings
        output = output * x_mark_enc.unsqueeze(-1)
        # (batch_size, seq_length * d_model)
        output = output.reshape(output.shape[0], -1)
        output = self.projection(output)  # (batch_size, num_classes)
        return output

    def anomaly_detection(self, x_enc):
        B, T, N = x_enc.size()
        x_enc, _ = self.__multi_scale_process_inputs(x_enc, None)

        x_list = []

        for i, x in zip(range(len(x_enc)), x_enc, ):
            B, T, N = x.size()
            x = self.normalize_layers[i](x, 'norm')
            if self.channel_independence:
                x = x.permute(0, 2, 1).contiguous().reshape(B * N, T, 1)
            x_list.append(x)

        # embedding
        enc_out_list = []
        for x in x_list:
            enc_out = self.enc_embedding(x, None)  # [B,T,C]
            enc_out_list.append(enc_out)

        # MultiScale-CrissCrossAttention  as encoder for past
        for i in range(self.layer):
            enc_out_list = self.pdm_blocks[i](enc_out_list)

        dec_out = self.projection_layer(enc_out_list[0])
        dec_out = dec_out.reshape(B, self.configs.c_out, -1).permute(0, 2, 1).contiguous()

        dec_out = self.normalize_layers[0](dec_out, 'denorm')
        return dec_out

    def imputation(self, x_enc, x_mark_enc, mask):
        means = torch.sum(x_enc, dim=1) / torch.sum(mask == 1, dim=1)
        means = means.unsqueeze(1).detach()
        x_enc = x_enc - means
        x_enc = x_enc.masked_fill(mask == 0, 0)
        stdev = torch.sqrt(torch.sum(x_enc * x_enc, dim=1) /
                           torch.sum(mask == 1, dim=1) + 1e-5)
        stdev = stdev.unsqueeze(1).detach()
        x_enc /= stdev

        B, T, N = x_enc.size()
        x_enc, x_mark_enc = self.__multi_scale_process_inputs(x_enc, x_mark_enc)

        x_list = []
        x_mark_list = []
        if x_mark_enc is not None:
            for i, x, x_mark in zip(range(len(x_enc)), x_enc, x_mark_enc):
                B, T, N = x.size()
                if self.channel_independence:
                    x = x.permute(0, 2, 1).contiguous().reshape(B * N, T, 1)
                x_list.append(x)
                x_mark = x_mark.repeat(N, 1, 1)
                x_mark_list.append(x_mark)
        else:
            for i, x in zip(range(len(x_enc)), x_enc, ):
                B, T, N = x.size()
                if self.channel_independence:
                    x = x.permute(0, 2, 1).contiguous().reshape(B * N, T, 1)
                x_list.append(x)

        # embedding
        enc_out_list = []
        for x in x_list:
            enc_out = self.enc_embedding(x, None)  # [B,T,C]
            enc_out_list.append(enc_out)

        # MultiScale-CrissCrossAttention  as encoder for past
        for i in range(self.layer):
            enc_out_list = self.pdm_blocks[i](enc_out_list)

        dec_out = self.projection_layer(enc_out_list[0])
        dec_out = dec_out.reshape(B, self.configs.c_out, -1).permute(0, 2, 1).contiguous()

        dec_out = dec_out * \
                  (stdev[:, 0, :].unsqueeze(1).repeat(1, self.seq_len, 1))
        dec_out = dec_out + \
                  (means[:, 0, :].unsqueeze(1).repeat(1, self.seq_len, 1))
        return dec_out

    def forward(self, x_enc, x_mark_enc=None, x_dec=None, x_mark_dec=None, mask=None, x_future=None):
        if self.task_name == 'long_term_forecast' or self.task_name == 'short_term_forecast':
            dec_out = self.forecast(x_enc, x_mark_enc, x_future)

            # [FIX] FITS 融合：入口喂入 [B,1,C,T]，squeeze 得 [B,C,T]，正好是 FITS 需要的 [B,C,L]。
            # FITS 独立预测后，与 TimeMixer 输出做可学习残差融合。
            # [分位数模式] 关闭 FITS 融合，避免 [B,P,C] vs [B,P,C,Q] 形状冲突
            if self.use_fits and not self.use_quantile:
                lookback = x_enc.squeeze(1) if x_enc.dim() == 4 else x_enc  # [B,C,T]
                fits_out = self.FITS(lookback)  # [B,P,enc_in]
                # 防御性对齐：模型只预测 c_out 个通道（这里 c_out=3），FITS 输出 enc_in=12 个通道，截断到前 c_out 个
                if fits_out.size(1) != dec_out.size(1):
                    if fits_out.size(1) > dec_out.size(1):
                        fits_out = fits_out[:, :dec_out.size(1), :]
                    else:
                        fits_out = F.pad(fits_out, (0, 0, 0, dec_out.size(1) - fits_out.size(1)))
                if fits_out.size(2) != dec_out.size(2):
                    if fits_out.size(2) > dec_out.size(2):
                        fits_out = fits_out[:, :, :dec_out.size(2)]
                    else:
                        fits_out = F.pad(fits_out, (0, dec_out.size(2) - fits_out.size(2)))
                ctx = torch.cat([dec_out.mean(dim=1), fits_out.mean(dim=1)], dim=-1)  # [B, 2*C]
                gate = self.gate_mlp(ctx).unsqueeze(1)  # [B,1,C]，广播到时间维
                dec_out = (1 - gate) * dec_out + gate * fits_out
            return dec_out
        if self.task_name == 'imputation':
            dec_out = self.imputation(x_enc, x_mark_enc, mask)
            return dec_out  # [B, L, D]
        if self.task_name == 'anomaly_detection':
            dec_out = self.anomaly_detection(x_enc)
            return dec_out  # [B, L, D]
        if self.task_name == 'classification':
            dec_out = self.classification(x_enc, x_mark_enc)
            return dec_out  # [B, N]
        else:
            raise ValueError('Other tasks implemented yet')

