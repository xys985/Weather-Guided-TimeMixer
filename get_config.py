import argparse
import os


class BaseConfig:
    """基类，包含所有模型共享的超参数"""

    def __init__(self):
        self.task_name = 'long_term_forecast'
        self.is_training = 1
        self.model_id = 'test'
        self.seq_len = 168
        self.label_len = 12
        self.pred_len = 24
        self.embed = 'timeF'
        self.activation = 'gelu'
        self.d_layers = 2
        self.hidden_size = 64
        self.seq_len = 168
        self.pred_len = 24
        self.enc_in = 12
        self.c_out = 12
        self.dropout = 0.1
        self.use_norm = 1
        self.channel_independence = 1
        self.decomp_method = 'moving_avg'
        self.moving_avg = 24
        self.factor = 1


class PatchTSTConfig(BaseConfig):
    def __init__(self):
        super().__init__()
        self.d_model = 64
        self.n_heads = 8
        self.e_layers = 2
        self.d_ff = 128
        self.enc_in = 12
        self.c_out = 3
        self.pred_len = 24

        self.lr = 0.002
        self.batchsize = 256
        self.epochs = 40
        self.weightdecay = 0.5
        self.decaypatience = 4


class TimeMixerConfig(BaseConfig):
    def __init__(self):
        super().__init__()
        self.task_name = "long_term_forecast"  # 任务类型，例如：'long_term_forecast'、'short_term_forecast'、'imputation' 等
        self.seq_len = 168  # 输入序列长度 T
        # 目标序列长度 L
        # [2026-10] 默认 24 步；做其他步长实验时改此处（助手会代改）
        self.pred_in_len = 24  # 预测时间步长

        self.pred_len = 24
        self.individual = True

        self.down_sampling_window = 2  # 下采样窗口大小
        self.channel_independence = False # 是否进行通道独立处理
        self.e_layers = 3  # 编码器层数（扩容60epoch验证失败，恢复）
        self.down_sampling_layers = 2  # 下采样层数
        self.enc_in = 12  # 输入通道数
        self.embed ='timeF'  # 嵌入层维度
        self.d_model = 64  # 模型内部表示的维度（d32欠拟合验证失败，恢复）
        self.freq = 'h'  # 数据的频率（如：'h'表示小时数据）
        self.dropout = 0.1  # Dropout比率
        self.use_norm = 1  # 是否使用归一化（1表示使用）
        self.c_out = 3  # 输出通道数（通常用于预测任务）
        self.num_class = 10  # 分类任务的类别数
        self.moving_avg = 3  # 趋势分解窗口（25验证失败：电+4.2%/冷+19.5%，恢复出厂）
        self.down_sampling_method = 'avg'  # 下采样方法（'max'、'avg'、'conv'）
        self.use_scale_weight = True  # 消融开关：True=可学习加权，False=等权求和
        self.use_context_weight = True  # 工况感知加权
        # [2026-10-22] 上下文表示与尺度权重的通用性修正（窗口均值⊕末端值 + 每通道独立
        # 尺度权重）。默认关，不影响既有 31 组实验；由环境变量 CTX_V2=1 开启。
        self.use_ctx_v2 = False
        # [2026-10-23] 是否让三通道各持一组独立多尺度权重；False 时仅启用上下文池化
        self.use_ctx_v2_pc = True
        # [2026-10-28] 尺度权重生成的末层零初始化：True 时 softmax 起点为等权平均，
        # 训练第 0 步与等权基线完全一致；False 保持原有的随机初始化。
        # 默认关（不影响既有 31 组实验），开启需设环境变量 CTX_ZERO=1。
        self.ctx_zero_init = bool(int(os.environ.get('CTX_ZERO', '0')))
        self.use_revin_slice = True  # 消融开关：True=切片，False=全通道均值
        self.use_level_corr = False  # 水平对齐校正：60epoch验证失败（电+1.1%/冷+5.9%），关闭
        self.use_freq_mixing = False  # TimeMixer++ 频域混合：60epoch验证崩溃（电+14.6%/冷+49.8%），关闭
        self.use_future_guide = True  # 未来气象引导的前瞻感知加权
        self.use_diff_target = False  # 日差分：60epoch完整验证失败（电+1.9%/冷+25%），关闭
        # [WRC 消融子开关] 默认均 True（完整 WRC）；单独关其一用于论文消融表
        self.use_wrc_level = True   # [消融完成] 恢复默认：完整 WRC
        self.use_wrc_shape = True   # [消融完成] 恢复默认：完整 WRC
        # [2026-10-21] WRC 水平项限幅改为相对量（相对当前预测水平），默认关以保持
        # 与既有 31 组实验完全一致；由环境变量 WRC_REL=1 开启做对比实验。
        self.use_wrc_rel = False
        self.d_ff = 64
        self.use_fits = False
        # [分位数回归] True=输出 [B,P,C,Q]（P10/P50/P90），False=普通点预测
        self.use_quantile = False  # 默认点预测（分位数模式会系统性拉低点预测精度）
        self.top_k = 5
        self.num_kernels = 4
        self.output_attention = False
        self.n_heads = 8
        self.d_ff = 64
        self.n_heads = 8
        self.factor = 1
        self.distil = True
        self.activation = 'gelu'
        self.d_layers = 2
        self.hidden_size = 64
        self.seq_len = 168
        self.pred_len = 24  # [2026-10] 默认 24 步（达标实验：整体 MAE 591.21）
        self.enc_in = 12
        self.c_out = 3

        self.lr = 0.00016
        self.batchsize = 256
        self.epochs = 60
        self.weightdecay = 0.8
        self.decaypatience = 6


class TimesNetConfig(BaseConfig):
    def __init__(self):
        super().__init__()

        # Task-related configurations
        self.task_name = "long_term_forecast"  # 任务类型，例如：'long_term_forecast', 'short_term_forecast', 'imputation', 'anomaly_detection', 'classification'
        self.seq_len = 168# 输入序列长度 T (例如，168表示一周的小时数据)
        self.label_len = 96  # 目标序列长度 L (用于预测的时间步数)
        self.pred_len = 96  # 预测时间步长
        self.e_layers = 2  # 编码器层数
        self.d_model = 32  # 模型的维度（例如：每个时间步的特征数量）
        self.dropout = 0.1  # Dropout比率
        self.freq = 'h'  # 数据频率（例如：'h'表示小时数据）

        # Embedding-related configurations
        self.enc_in = 12  # 输入特征的数量
        self.embed = 16  # 嵌入层的维度
        self.use_norm = 1  # 是否使用归一化（1表示使用）

        # Output-related configurations
        self.c_out = 3  # 输出通道数（通常用于回归任务）
        # self.num_class = 10  # 分类任务的类别数（如果是分类任务使用）
        self.num_kernels = 4
        self.output_attention = False
        self.n_heads = 8
        self.d_ff = 64
        self.factor = 1
        self.distil = True
        self.activation = 'gelu'
        self.d_layers = 2
        self.hidden_size = 64
        self.seq_len = 168
        self.pred_len = 24
        self.enc_in = 12
        self.c_out = 3  # [对比实验] 目标为 3 个负荷通道（原 12 与目标不匹配）
        # Time series specific configurations
        self.moving_avg = 3  # 时间序列分解中的移动平均窗口大小
        self.down_sampling_window = 2  # 下采样窗口大小
        self.channel_independence = False  # 是否进行通道独立处理
        self.down_sampling_layers = 2  # 下采样层数
        self.down_sampling_method = 'avg'  # 下采样方法（'max', 'avg', 'conv'）
        self.top_k = 5

        # Feed-forward layer dimension
        self.d_ff = 16  # Feed-forward层的维度

        self.lr = 0.00008
        self.batchsize = 256
        self.epochs = 40
        self.weightdecay = 0.8
        self.decaypatience = 5


class TSMixerConfig(BaseConfig):
    def __init__(self):
        super().__init__()

        # Task-related configurations
        self.task_name = "long_term_forecast"  # 任务类型，例如：'long_term_forecast', 'short_term_forecast', 'imputation', 'anomaly_detection', 'classification'
        self.seq_len = 168  # 输入序列长度 T (例如，168表示一周的小时数据)
        self.label_len = 96  # 目标序列长度 L (用于预测的时间步数)
        self.pred_len = 96  # 预测时间步长
        self.e_layers = 2  # 编码器层数
        self.d_model = 64  # 模型的维度（例如：每个时间步的特征数量）
        self.dropout = 0.2  # Dropout比率
        self.freq = 'h'  # 数据频率（例如：'h'表示小时数据）

        # 输入和输出的通道数，通常在时间序列预测任务中，这会是特征的数量
        self.enc_in = 12  # 输入特征维度 (例如：7个通道或7种特征)
        self.dec_in = 12  # 如果有解码器输入，通常与编码器相同

        self.lr = 0.0008
        self.batchsize = 256
        self.epochs = 40
        self.weightdecay = 0.5
        self.decaypatience = 4


class DLinearConfig(BaseConfig):
    def __init__(self):
        super().__init__()
        self.enc_in = 12
        self.c_out = 3
        self.seq_len = 168
        self.pred_len = 24
        self.moving_avg = 25
        self.individual = False
        self.lr = 0.001
        self.batchsize = 256
        self.epochs = 60
        self.weightdecay = 0.0
        self.decaypatience = 5


class FITSConfig(BaseConfig):
    def __init__(self):
        super().__init__()
        self.enc_in = 12
        self.seq_len = 168
        self.pred_len = 24
        self.individual = True

        self.lr = 0.001
        self.batchsize = 256
        self.epochs = 60
        self.weightdecay = 0.05
        self.decaypatience = 5


class CFCConfig(BaseConfig):
    def __init__(self):
        super().__init__()
        self.in_features = 12
        self.hidden_size = 64
        self.out_feature = 3
        self.seq_in_len = 168
        self.seq_out_len = 24  # [2026-10 同管线对照] 24 步；原值 96（train.py 不会覆盖此项）
        self.individual = True
        self.batch = 256
        self.pred_len = self.seq_out_len

        self.lr = 0.00016
        self.batchsize = 256
        self.epochs = 40
        self.weightdecay = 0.8
        self.decaypatience = 5



class iTransformerConfig(BaseConfig):
    def __init__(self):
        super().__init__()
        self.task_name = 'long_term_forecast'
        self.seq_len = 168
        self.label_len = 12
        self.pred_len = 24
        self.enc_in = 12
        self.c_out = 3
        self.d_model = 64
        self.n_heads = 8
        self.e_layers = 2
        self.d_ff = 128
        self.dropout = 0.1
        self.embed = 'timeF'
        self.freq = 'h'
        self.factor = 1
        self.activation = 'gelu'
        self.output_attention = False
        self.lr = 0.0005
        self.batchsize = 256
        self.epochs = 60
        self.weightdecay = 0.0
        self.decaypatience = 5


class AutoformerConfig(BaseConfig):
    def __init__(self):
        super().__init__()
        self.task_name = 'long_term_forecast'
        self.seq_len = 168
        self.label_len = 12
        self.pred_len = 24
        self.enc_in = 12
        self.dec_in = 12
        self.c_out = 12
        self.d_model = 64
        self.n_heads = 8
        self.e_layers = 2
        self.d_layers = 1
        self.d_ff = 128
        self.dropout = 0.1
        self.embed = 'timeF'
        self.freq = 'h'
        self.factor = 1
        self.activation = 'gelu'
        self.output_attention = False
        self.moving_avg = 25
        self.lr = 0.0005
        self.batchsize = 256
        self.epochs = 60
        self.weightdecay = 0.0
        self.decaypatience = 5



class TimeXerConfig(BaseConfig):
    """TimeXer（thuml/TimeXer）：外生变量感知的 Transformer 基线。
    采用其原文推荐结构；仅输入输出维度对齐本任务（12 入 → 3 出）。"""

    def __init__(self):
        super().__init__()
        self.features = 'M'          # 多变量模式
        self.patch_len = 16
        self.d_model = 128
        self.n_heads = 8
        self.e_layers = 2
        self.d_ff = 256
        self.enc_in = 12
        self.c_out = 3
        self.pred_len = 24
        self.pred_in_len = 24
        self.dropout = 0.1
        self.use_norm = 1
        self.embed = 'timeF'
        self.freq = 'h'
        self.factor = 1

        self.lr = 0.0001
        self.batchsize = 256
        self.epochs = 60
        self.weightdecay = 0.5
        self.decaypatience = 6


class SMambaConfig(BaseConfig):
    """S-Mamba 基线（变量 token + 双向选择性扫描）；训练策略与其它基线一致。"""

    def __init__(self):
        super().__init__()
        self.enc_in = 12
        self.c_out = 3
        self.seq_len = 168
        self.pred_len = 24
        self.d_model = 64
        self.d_state = 16
        self.e_layers = 2
        self.dropout = 0.1

        self.lr = 0.001
        self.batchsize = 256
        self.epochs = 60
        self.weightdecay = 0.05
        self.decaypatience = 5


def get_config(model_name: str):
    """根据模型名称获取特定的超参数配置"""
    if model_name in ('DLinear', 'DLinear_custom'):
        return DLinearConfig()
    if model_name in ('PatchTST', 'PatchTST_WRC'):
        return PatchTSTConfig()
    if model_name.startswith('TimeMixer'):  # TimeMixer / TimeMixerPlus / TimeMixerBase / TimeMixerPlus_<消融名> 共用同一配置
        return TimeMixerConfig()
    if model_name == 'TimesNet':
        return TimesNetConfig()
    if model_name == 'TimeXer':
        return TimeXerConfig()
    if model_name == 'TSMixer':
        return TSMixerConfig()
    if model_name in ('FITS', 'FITS_WRC', 'FITSflops'):
        return FITSConfig()
    if model_name in ('iTransformer', 'iTransformer_custom'):
        return iTransformerConfig()
    if model_name in ('Autoformer', 'Autoformer_custom'):
        return AutoformerConfig()
    if model_name == 'CFC':
        return CFCConfig()
    if model_name in ('S_Mamba', 'SMamba', 'S-Mamba'):
        return SMambaConfig()


    else:
        raise ValueError(f"Unsupported model name: {model_name}")





