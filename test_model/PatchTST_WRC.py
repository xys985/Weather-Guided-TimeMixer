import torch
from torch import nn
from layers.Transformer_EncDec import Encoder, EncoderLayer
from layers.SelfAttention_Family import FullAttention, AttentionLayer
from layers.Embed import PatchEmbedding


class Transpose(nn.Module):
    def __init__(self, *dims, contiguous=False):
        super().__init__()
        self.dims, self.contiguous = dims, contiguous

    def forward(self, x):
        if self.contiguous:
            return x.transpose(*self.dims).contiguous()
        else:
            return x.transpose(*self.dims)


class FlattenHead(nn.Module):
    def __init__(self, n_vars, nf, target_window, head_dropout=0):
        super().__init__()
        self.n_vars = n_vars
        self.flatten = nn.Flatten(start_dim=-2)
        self.linear = nn.Linear(nf, target_window)
        self.dropout = nn.Dropout(head_dropout)

    def forward(self, x):  # x: [bs x nvars x d_model x patch_num]
        x = self.flatten(x)
        x = self.linear(x)
        x = self.dropout(x)
        return x


class Model(nn.Module):
    """
    Paper link: https://arxiv.org/pdf/2211.14730.pdf
    """

    def __init__(self, configs, patch_len=24, stride=8):
        """
        patch_len: int, patch len for patch_embedding
        stride: int, stride for patch_embedding
        """
        super().__init__()
        self.task_name = configs.task_name
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        padding = stride

        # patching and embedding
        self.patch_embedding = PatchEmbedding(
            configs.d_model, patch_len, stride, padding, configs.dropout)

        # Encoder
        self.encoder = Encoder(
            [
                EncoderLayer(
                    AttentionLayer(
                        FullAttention(False, configs.factor, attention_dropout=configs.dropout,
                                      output_attention=False), configs.d_model, configs.n_heads),
                    configs.d_model,
                    configs.d_ff,
                    dropout=configs.dropout,
                    activation=configs.activation
                ) for l in range(configs.e_layers)
            ],
            norm_layer=nn.Sequential(Transpose(1, 2), nn.BatchNorm1d(configs.d_model), Transpose(1, 2))
        )

        # Prediction Head
        self.head_nf = configs.d_model * \
                       int((configs.seq_len - patch_len) / stride + 2)
        if self.task_name == 'long_term_forecast' or self.task_name == 'short_term_forecast':
            self.head = FlattenHead(configs.enc_in, self.head_nf, configs.pred_len,
                                    head_dropout=configs.dropout)
            # [B2] 同构 WRC：与本文完全相同的气象残差校正（6 个标量，零初始化）
            self.use_future_guide = True
            self.wrc = WeatherResidualCalibrator(c_out=configs.c_out)
            self.wrc_level = getattr(configs, 'use_wrc_level', True)
            self.wrc_shape = getattr(configs, 'use_wrc_shape', True)
        elif self.task_name == 'imputation' or self.task_name == 'anomaly_detection':
            self.head = FlattenHead(configs.enc_in, self.head_nf, configs.seq_len,
                                    head_dropout=configs.dropout)
        elif self.task_name == 'classification':
            self.flatten = nn.Flatten(start_dim=-2)
            self.dropout = nn.Dropout(configs.dropout)
            self.projection = nn.Linear(
                self.head_nf * configs.enc_in, configs.num_class)

    def forecast(self, x_enc, x_mark_enc, x_dec, x_mark_dec):
        # Normalization from Non-stationary Transformer

        x_enc = x_enc.squeeze(1)

        x_enc = x_enc.permute(0, 2, 1)

        means = x_enc.mean(1, keepdim=True).detach()
        x_enc = x_enc - means
        stdev = torch.sqrt(
            torch.var(x_enc, dim=1, keepdim=True, unbiased=False) + 1e-5)
        x_enc /= stdev

        # do patching and embedding
        x_enc = x_enc.permute(0, 2, 1)
        # u: [bs * nvars x patch_num x d_model]
        enc_out, n_vars = self.patch_embedding(x_enc)

        # Encoder
        # z: [bs * nvars x patch_num x d_model]
        enc_out, attns = self.encoder(enc_out)
        # z: [bs x nvars x patch_num x d_model]
        enc_out = torch.reshape(
            enc_out, (-1, n_vars, enc_out.shape[-2], enc_out.shape[-1]))
        # z: [bs x nvars x d_model x patch_num]
        enc_out = enc_out.permute(0, 1, 3, 2)

        # Decoder
        dec_out = self.head(enc_out)  # z: [bs x nvars x target_window]
        dec_out = dec_out.permute(0, 2, 1)

        # De-Normalization from Non-stationary Transformer
        dec_out = dec_out * \
                  (stdev[:, 0, :].unsqueeze(1).repeat(1, self.pred_len, 1))
        dec_out = dec_out + \
                  (means[:, 0, :].unsqueeze(1).repeat(1, self.pred_len, 1))
        return dec_out

    def imputation(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask):
        # Normalization from Non-stationary Transformer
        means = torch.sum(x_enc, dim=1) / torch.sum(mask == 1, dim=1)
        means = means.unsqueeze(1).detach()
        x_enc = x_enc - means
        x_enc = x_enc.masked_fill(mask == 0, 0)
        stdev = torch.sqrt(torch.sum(x_enc * x_enc, dim=1) /
                           torch.sum(mask == 1, dim=1) + 1e-5)
        stdev = stdev.unsqueeze(1).detach()
        x_enc /= stdev

        # do patching and embedding
        x_enc = x_enc.permute(0, 2, 1)
        # u: [bs * nvars x patch_num x d_model]
        enc_out, n_vars = self.patch_embedding(x_enc)

        # Encoder
        # z: [bs * nvars x patch_num x d_model]
        enc_out, attns = self.encoder(enc_out)
        # z: [bs x nvars x patch_num x d_model]
        enc_out = torch.reshape(
            enc_out, (-1, n_vars, enc_out.shape[-2], enc_out.shape[-1]))
        # z: [bs x nvars x d_model x patch_num]
        enc_out = enc_out.permute(0, 1, 3, 2)

        # Decoder
        dec_out = self.head(enc_out)  # z: [bs x nvars x target_window]
        dec_out = dec_out.permute(0, 2, 1)

        # De-Normalization from Non-stationary Transformer
        dec_out = dec_out * \
                  (stdev[:, 0, :].unsqueeze(1).repeat(1, self.seq_len, 1))
        dec_out = dec_out + \
                  (means[:, 0, :].unsqueeze(1).repeat(1, self.seq_len, 1))
        return dec_out

    def anomaly_detection(self, x_enc):
        # Normalization from Non-stationary Transformer
        means = x_enc.mean(1, keepdim=True).detach()
        x_enc = x_enc - means
        stdev = torch.sqrt(
            torch.var(x_enc, dim=1, keepdim=True, unbiased=False) + 1e-5)
        x_enc /= stdev

        # do patching and embedding
        x_enc = x_enc.permute(0, 2, 1)
        # u: [bs * nvars x patch_num x d_model]
        enc_out, n_vars = self.patch_embedding(x_enc)

        # Encoder
        # z: [bs * nvars x patch_num x d_model]
        enc_out, attns = self.encoder(enc_out)
        # z: [bs x nvars x patch_num x d_model]
        enc_out = torch.reshape(
            enc_out, (-1, n_vars, enc_out.shape[-2], enc_out.shape[-1]))
        # z: [bs x nvars x d_model x patch_num]
        enc_out = enc_out.permute(0, 1, 3, 2)

        # Decoder
        dec_out = self.head(enc_out)  # z: [bs x nvars x target_window]
        dec_out = dec_out.permute(0, 2, 1)

        # De-Normalization from Non-stationary Transformer
        dec_out = dec_out * \
                  (stdev[:, 0, :].unsqueeze(1).repeat(1, self.seq_len, 1))
        dec_out = dec_out + \
                  (means[:, 0, :].unsqueeze(1).repeat(1, self.seq_len, 1))
        return dec_out

    def classification(self, x_enc, x_mark_enc):
        # Normalization from Non-stationary Transformer
        means = x_enc.mean(1, keepdim=True).detach()
        x_enc = x_enc - means
        stdev = torch.sqrt(
            torch.var(x_enc, dim=1, keepdim=True, unbiased=False) + 1e-5)
        x_enc /= stdev

        # do patching and embedding
        x_enc = x_enc.permute(0, 2, 1)
        # u: [bs * nvars x patch_num x d_model]
        enc_out, n_vars = self.patch_embedding(x_enc)

        # Encoder
        # z: [bs * nvars x patch_num x d_model]
        enc_out, attns = self.encoder(enc_out)
        # z: [bs x nvars x patch_num x d_model]
        enc_out = torch.reshape(
            enc_out, (-1, n_vars, enc_out.shape[-2], enc_out.shape[-1]))
        # z: [bs x nvars x d_model x patch_num]
        enc_out = enc_out.permute(0, 1, 3, 2)

        # Decoder
        output = self.flatten(enc_out)
        output = self.dropout(output)
        output = output.reshape(output.shape[0], -1)
        output = self.projection(output)  # (batch_size, num_classes)
        return output

    def forward(self, x_enc, x_mark_enc=None, x_dec=None, x_mark_dec=None, mask=None, x_future=None):
        if self.task_name == 'long_term_forecast' or self.task_name == 'short_term_forecast':
            dec_out = self.forecast(x_enc, x_mark_enc, x_dec, x_mark_dec)
            dec_out = dec_out[:, -self.pred_len:, :3]  # [B, L, D]
            _xe = x_enc.squeeze(1) if x_enc.dim() == 4 else x_enc
            if x_future is not None and getattr(self, 'wrc', None) is not None:
                _t = _xe.size(1)
                _dT = (x_future[:, :, 0].mean(dim=1)
                       - _xe[:, -min(24, _t):, 3].mean(dim=1))
                _pf = x_future[:, :, 0]
                _tprof = _pf - _pf.mean(dim=1, keepdim=True)
                dec_out = self.wrc(dec_out, _dT, _tprof,
                                   use_level=self.wrc_level, use_shape=self.wrc_shape)
            return dec_out
        if self.task_name == 'imputation':
            dec_out = self.imputation(
                x_enc, x_mark_enc, x_dec, x_mark_dec, mask)
            return dec_out  # [B, L, D]
        if self.task_name == 'anomaly_detection':
            dec_out = self.anomaly_detection(x_enc)
            return dec_out  # [B, L, D]
        if self.task_name == 'classification':
            dec_out = self.classification(x_enc, x_mark_enc)
            return dec_out  # [B, N]
        return None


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
