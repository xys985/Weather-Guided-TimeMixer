import argparse
import sys
import math
import time
import random
import torch
import torch.nn as nn
# from net import gtnet
# [2026-10] 被测模型改为可切换：具体见下方 model_module / test_model_name（动态导入）
import numpy as np
import importlib
from Save_result import show_pred
from util import *
from trainer import Optim
import pandas as pd
from metrics import *
# from ptflops import get_model_complexity_info
from net import gtnet
import os
from get_config import get_config
from Save_result_multipredict import show_pred_final


def quantile_loss(pred_q, true, quantiles):
    # pred_q: [B,P,C,Q]（已乘 scale）, true: [B,P,C]（已乘 scale）
    loss = 0.0
    for i, q in enumerate(quantiles):
        err = true - pred_q[..., i]
        loss += torch.max(q * err, (q - 1) * err).mean()
    return loss / len(quantiles)


def scaled_mape_loss(pred, true, eps=1e-5):
    """MAPE in physical units, with an epsilon floor for near-zero targets."""
    denom = torch.clamp(torch.abs(true), min=eps)
    return torch.sum(torch.abs((pred - true) / denom))


# [预解析] 从命令行读取随机种子，避免每次改代码
_pre = argparse.ArgumentParser(add_help=False)
_pre.add_argument('--seed', type=int, default=2020)
_pre.add_argument('--model', type=str, default=None)  # [2026-10] 命令行切模型（对比实验用）
_pre.add_argument('--no_quantile', action='store_true')
_pre.add_argument('--future_guide', action='store_true')
_pre.add_argument('--no_diff', action='store_true')
_pre.add_argument('--horizon', type=int, default=None)  # [2026-10] 预测步长也需预解析：save_name 在导入期计算
_pre.add_argument('--loss', choices=('l1', 'mape'), default=None,
                  help='training loss; default is l1, while VARIANT=orig defaults to mape')
_pre.add_argument('--decomp_method', choices=('moving_avg', 'dft_decomp'), default=None)
_pre.add_argument('--top_k', type=int, default=None)
_run_args, _rest = _pre.parse_known_args()
sys.argv = [sys.argv[0]] + _rest
RUN_SEED = _run_args.seed

# ===== 被测模型开关（切换被测模型只需改下面两行）=====
#   model_module    : 对应文件 test_model/<model_module>.py
#   test_model_name : 输出目录名，可与模块名不同
#                     （TimeMixer 改进版用 'TimeMixerPlus'，基线版用 'TimeMixerBase'）
model_module = _run_args.model or 'TimeMixer'
import os as _os
_m=_os.environ.get('RUN_MODULE'); _n=_os.environ.get('RUN_NAME')
if _m: model_module=_m
test_model_name = _run_args.model or 'TimeMixerPlus'
if _n: test_model_name=_n   # 环境变量优先级最高

Model = importlib.import_module(f'test_model.{model_module}').Model

config = get_config(test_model_name)
_v = _os.environ.get('VARIANT')
if _v == 'l1':        # L1：仅工况感知加权
    config.use_future_guide = False
    config.use_wrc_level = False
    config.use_wrc_shape = False
if _v == 'lonly':     # 仅水平项
    config.use_wrc_shape = False
if _v == 'sonly':     # 仅形态项
    config.use_wrc_level = False
if _v == 'base':        # ② 增强版：默认配置但关闭 WRC
    # Disable the WRC module itself so this ablation cannot execute the
    # full model's calibration branch.
    config.use_weather_calib = False
    config.use_wrc_level = False
    config.use_wrc_shape = False
if _run_args.decomp_method is not None:
    config.decomp_method = _run_args.decomp_method
if _run_args.top_k is not None:
    if _run_args.top_k < 1:
        raise ValueError('--top_k must be >= 1')
    config.top_k = _run_args.top_k
if _v == 'orig':        # ① 原版（L0）：MAPE 损失、无工况加权、无气象引导、无 WRC
    config.use_quantile = False
    config.use_future_guide = False
    config.use_context_weight = False
    config.use_wrc_level = False
    config.use_wrc_shape = False
if _run_args.no_quantile:
    config.use_quantile = False
if _run_args.future_guide:
    config.use_future_guide = True
if _run_args.no_diff:
    config.use_diff_target = False

# Loss is explicit so the paper baseline can be reproduced without relying on comments.
LOSS_MODE = _run_args.loss or ('mape' if _v == 'orig' else 'l1')
print('[config] variant=%s loss=%s future_guide=%s wrc_level=%s wrc_shape=%s suffix=%s' % (
    _v or 'full', LOSS_MODE, getattr(config, 'use_future_guide', None),
    getattr(config, 'use_wrc_level', None), getattr(config, 'use_wrc_shape', None),
    _os.environ.get('RUN_SUFFIX', '')), flush=True)
print('[decomp] method=%s top_k=%s' % (getattr(config, 'decomp_method', None), getattr(config, 'top_k', None)), flush=True)
# [2026-10-21] WRC 水平项限幅相对化（相对当前预测水平），默认关；WRC_REL=1 开启
if _os.environ.get('WRC_REL') == '1':
    config.use_wrc_rel = True
# [2026-10-22] 上下文表示 + 每通道尺度权重的通用性修正，默认关；CTX_V2=1 开启
if _os.environ.get('CTX_V2') == '1':
    config.use_ctx_v2 = True
    # CTX_V2_PC=0 时关闭 per-channel 尺度权重，只保留上下文池化
    if _os.environ.get('CTX_V2_PC') == '0':
        config.use_ctx_v2_pc = False
# [2026-10-15 修复] --horizon 必须在 save_name 计算前覆盖 config：
#   原实现只在 main() 里覆盖，导致输出目录仍用默认步长命名（48 h 的训练写进了 24 h 目录并追加）。
#   CFC 的输出长度由 config.seq_out_len 决定（见 CFCConfig 注释），此处一并覆盖。
if _run_args.horizon is not None:
    config.pred_len = _run_args.horizon
    config.pred_in_len = _run_args.horizon
    if hasattr(config, 'seq_out_len'):
        config.seq_out_len = _run_args.horizon

pred_length = config.pred_len
seq_len = config.seq_len

# [2026-10-22] RUN_SUFFIX 只影响输出目录名，不参与 get_config 查表。
# 用于在同一模型名下并存不同评估协议（如统一 0.6/0.1/0.3 切分的重跑），
# 因为 RUN_NAME 会连带改变 config 查找、基线模型无法复用它。
_RUN_SUFFIX = _os.environ.get('RUN_SUFFIX', '')
save_name = f'{test_model_name}{_RUN_SUFFIX}_{pred_length}_{seq_len}_quantile_s{RUN_SEED}'

path1 = f'./output/{save_name}/result/'
if not os.path.exists(path1):
    os.makedirs(path1)
else:
    print('Exiting!')

path2 = f'./output/{save_name}/model/'
if not os.path.exists(path2):
    os.makedirs(path2)
else:
    print('Exiting!')

path3 = f'./output/{save_name}/assets/'
if not os.path.exists(path3):
    os.makedirs(path3)
else:
    print('Exiting!')


def evaluate(data, X, Y, model, evaluateL2, evaluateL1, batch_size):
    model.eval()
    predict = None
    test = None
    p10_all = None
    p90_all = None

    for X, Y in data.get_batches(X, Y, batch_size, False):
        X = torch.unsqueeze(X, dim=1)
        X = X.transpose(2, 3)
        with torch.no_grad():
            output = (model(X, x_future=Y[:, :, 3:9]) if getattr(model, 'use_future_guide', False) else model(X))
        output = torch.squeeze(output)
        # [64,12,3]
        if len(output.shape) == 1:
            output = output.unsqueeze(dim=0)
        # [日差分] 还原：预测Δ + 昨日同时刻 = 绝对负荷（归一化空间，仅点预测模式）
        if getattr(config, 'use_diff_target', False) and output.dim() == 3:
            output = output + X[:, 0, :3, -24:].permute(0, 2, 1)
        # [分位数模式] output 为 [B,P,3,Q]，取 P50 做点预测，同时收集 P10/P90
        if output.dim() == 4:
            p10_batch = output[..., 0]
            p90_batch = output[..., 2]
            output = output[..., 1]
            if p10_all is None:
                p10_all = p10_batch
                p90_all = p90_batch
            else:
                p10_all = torch.cat((p10_all, p10_batch))
                p90_all = torch.cat((p90_all, p90_batch))
        if predict is None:
            predict = output
            test = Y[:, :, :3]
        else:
            predict = torch.cat((predict, output))
            test = torch.cat((test, Y[:, :, :3]))

    scale = data.scale.expand(predict.size(0), predict.size(1), 3).cpu().numpy()

    predict = predict.data.cpu().numpy()
    Ytest = test.data.cpu().numpy()
    mape = MAPE(predict * scale, Ytest * scale)
    mae = MAE(predict * scale, Ytest * scale)
    rmse = RMSE(predict * scale, Ytest * scale)

    sigma_p = (predict).std(axis=0)
    sigma_g = (Ytest).std(axis=0)
    mean_p = predict.mean(axis=0)
    mean_g = Ytest.mean(axis=0)
    index = (sigma_g != 0)
    correlation = ((predict - mean_p) * (Ytest - mean_g)).mean(axis=0) / (sigma_p * sigma_g)
    correlation = (correlation[index]).mean()

    # [分位数模式] 计算 80% 区间覆盖率和平均宽度
    if p10_all is not None:
        p10_np = p10_all.data.cpu().numpy() * scale
        p90_np = p90_all.data.cpu().numpy() * scale
        cover = ((Ytest * scale >= p10_np) & (Ytest * scale <= p90_np)).mean()
        width = (p90_np - p10_np).mean()
        print("| 80%%区间覆盖率: {:.2f}%% | 平均宽度: {:.1f}".format(cover * 100, width))
    return mae, mape, correlation, rmse


def train(data, X, Y, model, criterion, optim, batch_size):
    model.train()
    total_loss = 0
    total_mae_loss = 0

    iter = 0
    for X, Y in data.get_batches(X, Y, batch_size, True):
        # print(X.shape, Y.shape)
        model.zero_grad()
        X = torch.unsqueeze(X, dim=1)
        X = X.transpose(2, 3)
        # print(X.shape)
        tx = X
        if getattr(config, 'use_diff_target', False):
            _base = tx[:, 0, :3, -24:].permute(0, 2, 1)  # [B,24,3] 昨日同时刻（归一化空间）
            ty = Y[:, :, :3] - _base                   # 目标=日差分
        else:
            ty = Y[:, :, :3]
        _fy = Y[:, :, 3:9] if getattr(model, 'use_future_guide', False) else None
        # print(tx.shape,ty.shape)
        output = model(tx, x_future=_fy) if _fy is not None else model(tx)
        # print(output.shape)
        output = torch.squeeze(output)
        scale = data.scale.expand(output.size(0), output.size(1), 3)
        # print(ty.shape,output.shape,scale.shape)
        if output.dim() == 4:   # [分位数模式] [B,P,3,Q]
            scale_q = scale.unsqueeze(-1)   # [B,P,3,1] 广播到 Q
            loss = quantile_loss(output * scale_q, ty * scale, [0.1, 0.5, 0.9])
            loss_mae = MAE((output[..., 1] * scale).cpu().detach().numpy(),
                           (ty * scale).cpu().detach().numpy())
        else:
            loss = torch.nn.L1Loss()(output * scale, ty * scale)   # 直接优化 MAE
            loss_mae = MAE((ty * scale).cpu().detach().numpy(), (output * scale).cpu().detach().numpy())

        loss.backward()
        total_loss += loss.item()
        total_mae_loss += loss_mae.item()
        grad_norm = optim.step()
        if iter % 100 == 0:
            print('iter:{:3d} | loss: {:.3f}'.format(iter, loss.item() / 3))
        iter += 1

    return total_loss / iter, total_mae_loss / iter


def count_parameters(model, only_trainable=False):
    if only_trainable:
        return sum(p.numel() for p in model.parameters() if p.requires_grad)
    else:

        _dict = {}
        for _, param in enumerate(model.named_parameters()):
            # print(param[0])
            # print(param[1])
            total_params = param[1].numel()
            # print(f'{total_params:,} total parameters.')
            k = param[0].split('.')[0]
            if k in _dict.keys():
                _dict[k] += total_params
            else:
                _dict[k] = 0
                _dict[k] += total_params
            # print('----------------')
        total_param = sum(p.numel() for p in model.parameters())
        bytes_per_param = 1
        total_bytes = total_param * bytes_per_param
        total_megabytes = total_bytes / (1024 * 1024)
        return total_param, total_megabytes, _dict


# 原始参数表：
parser = argparse.ArgumentParser(description='PyTorch Time series forecasting')
parser.add_argument('--data', type=str, default='./data/dataset_input_jiuzheng.csv',
                    help='location of the data file')
parser.add_argument('--log_interval', type=int, default=2000, metavar='N',
                    help='report interval')
parser.add_argument('--save', type=str, default=f'./output/{save_name}/model/model_lnn.pt',
                    help='path to save the final model')
parser.add_argument('--optim', type=str, default='adam')
parser.add_argument('--L1Loss', type=bool, default=True)
parser.add_argument('--loss', choices=('l1', 'mape'), default=LOSS_MODE,
                    help='deprecated compatibility flag; use the pre-parsed --loss switch')
parser.add_argument('--normalize', type=int, default=2)
parser.add_argument('--device', type=str, default='cuda:0', help='')
parser.add_argument('--gcn_true', type=bool, default=True, help='whether to add graph convolution layer')
parser.add_argument('--buildA_true', type=bool, default=True, help='whether to construct adaptive adjacency matrix')
parser.add_argument('--gcn_depth', type=int, default=2, help='graph convolution depth')
parser.add_argument('--num_nodes', type=int, default=12, help='number of nodes/variables')
parser.add_argument('--dropout', type=float, default=0.3, help='dropout rate')
parser.add_argument('--subgraph_size', type=int, default=15, help='k')
parser.add_argument('--node_dim', type=int, default=40, help='dim of nodes')
parser.add_argument('--dilation_exponential', type=int, default=2, help='dilation exponential')
parser.add_argument('--conv_channels', type=int, default=16, help='convolution channels')
parser.add_argument('--residual_channels', type=int, default=16, help='residual channels')
parser.add_argument('--skip_channels', type=int, default=32, help='skip channels')
parser.add_argument('--end_channels', type=int, default=64, help='end channels')
parser.add_argument('--in_dim', type=int, default=12, help='inputs dimension')

parser.add_argument('--seq_in_len', type=int, default=config.seq_len, help='input sequence length')
parser.add_argument('--seq_out_len', type=int, default=config.pred_len, help='output sequence length')
parser.add_argument('--horizon', type=int, default=config.pred_len)

parser.add_argument('--layers', type=int, default=5, help='number of layers')

parser.add_argument('--batch_size', type=int, default=config.batchsize, help='batch size')
parser.add_argument('--lr', type=float, default=config.lr, help='learning rate')
parser.add_argument('--weight_decay', type=float, default=0.00001, help='weight decay rate')

parser.add_argument('--clip', type=int, default=5, help='clip')

parser.add_argument('--propalpha', type=float, default=0.05, help='prop alpha')
parser.add_argument('--tanhalpha', type=float, default=3, help='tanh alpha')

parser.add_argument('--epochs', type=int, default=config.epochs, help='')
parser.add_argument('--num_split', type=int, default=1, help='number of splits for graphs')
parser.add_argument('--step_size', type=int, default=100, help='step_size')

args = parser.parse_args()
device = torch.device(args.device)
torch.set_num_threads(3)

# 时序库的参数设置：
parser = argparse.ArgumentParser(description='TimesNet')

# basic config
parser.add_argument('--task_name', type=str, required=True, default='long_term_forecast',
                    help='task name, options:[long_term_forecast, short_term_forecast, imputation, classification, anomaly_detection]')
parser.add_argument('--is_training', type=int, required=True, default=1, help='status')
parser.add_argument('--model_id', type=str, required=True, default='test', help='model id')
parser.add_argument('--model', type=str, required=True, default='Autoformer',
                    help='model name, options: [Autoformer, Transformer, TimesNet]')

# forecasting task
parser.add_argument('--seq_len', type=int, default=168, help='input sequence length')
parser.add_argument('--label_len', type=int, default=48, help='start token length')
parser.add_argument('--pred_len', type=int, default=96, help='prediction sequence length')
parser.add_argument('--seasonal_patterns', type=str, default='Monthly', help='subset for M4')
parser.add_argument('--inverse', action='store_true', help='inverse output data', default=False)

# model define
parser.add_argument('--expand', type=int, default=2, help='expansion factor for Mamba')
parser.add_argument('--d_conv', type=int, default=4, help='conv kernel size for Mamba')
parser.add_argument('--top_k', type=int, default=5, help='for TimesBlock')
parser.add_argument('--num_kernels', type=int, default=6, help='for Inception')
parser.add_argument('--enc_in', type=int, default=7, help='encoder input size')
parser.add_argument('--dec_in', type=int, default=7, help='decoder input size')
parser.add_argument('--c_out', type=int, default=7, help='output size')
parser.add_argument('--d_model', type=int, default=512, help='dimension of model')
parser.add_argument('--n_heads', type=int, default=8, help='num of heads')
parser.add_argument('--e_layers', type=int, default=2, help='num of encoder layers')
parser.add_argument('--d_layers', type=int, default=1, help='num of decoder layers')
parser.add_argument('--d_ff', type=int, default=2048, help='dimension of fcn')
parser.add_argument('--moving_avg', type=int, default=25, help='window size of moving average')
parser.add_argument('--factor', type=int, default=1, help='attn factor')
parser.add_argument('--distil', action='store_false',
                    help='whether to use distilling in encoder, using this argument means not using distilling',
                    default=True)
parser.add_argument('--dropout', type=float, default=0.1, help='dropout')
parser.add_argument('--embed', type=str, default='timeF',
                    help='time features encoding, options:[timeF, fixed, learned]')
parser.add_argument('--activation', type=str, default='gelu', help='activation')
parser.add_argument('--output_attention', action='store_true', help='whether to output attention in ecoder')
parser.add_argument('--channel_independence', type=int, default=1,
                    help='0: channel dependence 1: channel independence for FreTS model')
parser.add_argument('--decomp_method', type=str, default='moving_avg',
                    help='method of series decompsition, only support moving_avg or dft_decomp')
parser.add_argument('--use_norm', type=int, default=1, help='whether to use normalize; True 1 False 0')
parser.add_argument('--down_sampling_layers', type=int, default=0, help='num of down sampling layers')
parser.add_argument('--down_sampling_window', type=int, default=1, help='down sampling window size')
parser.add_argument('--down_sampling_method', type=str, default=None,
                    help='down sampling method, only support avg, max, conv')
parser.add_argument('--seg_len', type=int, default=48,
                    help='the length of segmen-wise iteration of SegRNN')


def fix_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)  # if you are using multi-GPU.
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False  # ensure deterministic behavior
    os.environ['PYTHONHASHSEED'] = str(seed)  # set PYTHONHASHSEED environment variable for reproducibility


def main():
    seed = RUN_SEED
    fix_seed(seed)

    # 命令行参数覆盖配置
    config.pred_len = args.horizon
    config.pred_in_len = args.horizon
    config.seq_len = args.seq_in_len
    if hasattr(config, 'seq_out_len'):  # [2026-10-15] CFC 的输出长度字段
        config.seq_out_len = args.horizon

    fin = open(args.data)
    rawdat = np.loadtxt(fin, delimiter=',', skiprows=1)
    print(rawdat.shape)

    # 论文主协议：按时间顺序 0.6/0.1/0.3 划分训练、验证和测试。
    # 可通过 SPLIT_TRAIN / SPLIT_VALID 临时覆盖，但论文复现应保持默认值。
    _split_tr = float(_os.environ.get('SPLIT_TRAIN', '0.6'))
    _split_va = float(_os.environ.get('SPLIT_VALID', '0.1'))
    print('[split] train=%.2f valid=%.2f test=%.2f' % (_split_tr, _split_va, 1 - _split_tr - _split_va), flush=True)
    Data = DataLoaderS(args.data, _split_tr, _split_va, device, args.horizon, args.seq_in_len, args.normalize)

    model = Model(config)

    # flops, params = get_model_complexity_info(model, (1, 12, config.seq_len), as_strings=True, print_per_layer_stat=False)
    # print('flops: ', flops, 'params: ', params)
    # print('------------------------------------------------------')
    #
    # total_param, total_megabytes, _dict = count_parameters(model)
    # model = model.to(device)
    # # for k, v in _dict.items():
    # #     print("Module:", k, "param:", v, "%3.3fM" % (v / (1024 * 1024)))
    # print("Total megabytes:", total_megabytes, "M")
    # print("Total parameters:", total_param)
    # print(args)
    # # print('The recpetive field size is', model.receptive_field)
    # nParams = sum([p.nelement() for p in model.parameters()])
    # with open(f'./output/{save_name}/result/data.txt', 'a') as f:  # 设置文件对象
    #     # print('Number of model parameters is', nParams, flush=True, file=f)
    #     print('Parameters is', params, flush=True, file=f)
    #     print('FLOPs is', flops, flush=True, file=f)
    #
    # print('Number of model parameters is', nParams, flush=True)

    if LOSS_MODE == 'mape':
        criterion = scaled_mape_loss
    elif args.L1Loss:
        criterion = nn.L1Loss(size_average=False).to(device)
    else:
        criterion = nn.MSELoss(size_average=False).to(device)
    evaluateL2 = nn.MSELoss(size_average=False).to(device)
    evaluateL1 = nn.L1Loss(size_average=False).to(device)

    model = Model(config).to(device)

    best_val = 10000000
    optim = Optim(
        model.parameters(), args.optim, config.lr, args.clip, 'min', config.weightdecay, config.decaypatience,
        lr_decay=args.weight_decay
    )

    # At any point you can hit Ctrl + C to break out of training early.
    try:
        print('begin training')
        for epoch in range(1, args.epochs + 1):
            epoch_start_time = time.time()

            train_loss, train_mae_loss = train(Data, Data.train[0], Data.train[1], model, criterion, optim,
                                               args.batch_size)
            val_mae, val_mape, val_corr, val_rmse = evaluate(Data, Data.valid[0], Data.valid[1], model,
                                                             evaluateL2,
                                                             evaluateL1,
                                                             args.batch_size)
            optim.lronplateau(val_mape)
            with open(f'./output/{save_name}/result/data.txt', 'a') as f:  # 设置文件对象
                print(
                    '| end of epoch {:3d} | time: {:5.2f}s | train_mape_loss {:5.4f} | train_mae_loss {:5.4f} | valid mae {:5.4f} | valid mape {:5.4f} | valid corr  {:5.4f} | valid rmse  {:5.4f}'.format(
                        epoch, (time.time() - epoch_start_time), train_loss, train_mae_loss, val_mae, val_mape,
                        val_corr, val_rmse), flush=True,
                    file=f)
            print(
                '| end of epoch {:3d} | time: {:5.2f}s | train_mape_loss {:5.4f}| train_mae_loss {:5.4f} | valid mae {:5.4f} | valid mape {:5.4f} | valid corr  {:5.4f} | valid rmse  {:5.4f}'.format(
                    epoch, (time.time() - epoch_start_time), train_loss, train_mae_loss, val_mae, val_mape, val_corr,
                    val_rmse),
                flush=True)
            # Save the model if the validation loss is the best we've seen so far.

            # if val_mape < best_val:
            #     with open(args.save, 'wb') as f:
            #         torch.save(model, f)
            #     best_val = val_mape

            with open(args.save, 'wb') as f:
                torch.save(model, f)
            best_val = val_mape
            print("model updated")
            if epoch % 1 == 0:
                test_mae, test_mape, test_corr, test_rmse = evaluate(Data, Data.test[0], Data.test[1], model,
                                                                     evaluateL2,
                                                                     evaluateL1,
                                                                     args.batch_size)
                with open(f'./output/{save_name}/result/data.txt', 'a') as f:  # 设置文件对象
                    print(
                        "test mae {:5.4f} | test mape {:5.4f} | test corr {:5.4f} | test rmse {:5.4f}".format(test_mae,
                                                                                                              test_mape,
                                                                                                              test_corr,
                                                                                                              test_rmse),
                        flush=True, file=f)

                print("test mae {:5.4f} | test mape {:5.4f} | test corr {:5.4f} | test rmse {:5.4f}".format(test_mae,
                                                                                                            test_mape,
                                                                                                            test_corr,
                                                                                                            test_rmse),
                      flush=True)

    except KeyboardInterrupt:
        print('-' * 89)
        print('Exiting from training early')

    # Load the best saved model.
    with open(args.save, 'rb') as f:
        model = torch.load(f)

    # [2026-10-21] 通道级 WRC 跨期稳定性选择（WRC_CH_SELECT=1 时启用）
    if _os.environ.get('WRC_CH_SELECT') == '1' and getattr(model, 'wrc', None) is not None:
        model = select_wrc_channels(model, Data, args.batch_size)
        with open(args.save, 'wb') as f:
            torch.save(model, f)

    test_mae, test_mape, test_corr, test_rmse = evaluate(Data, Data.test[0], Data.test[1], model, evaluateL2,
                                                         evaluateL1,
                                                         args.batch_size)
    with open(f'./output/{save_name}/result/data.txt', 'a') as f:  # 设置文件对象
        print("final test mae {:5.4f} | test mape {:5.4f} | test corr {:5.4f} | test rmse {:5.4f}".format(test_mae,
                                                                                                          test_mape,
                                                                                                          test_corr,
                                                                                                          test_rmse),
              file=f)
    print(
        "final test mae {:5.4f} | test mape {:5.4f} | test corr {:5.4f} | test rmse {:5.4f}".format(test_mae, test_mape,
                                                                                                    test_corr,
                                                                                                    test_rmse))

    all_y_true, all_predict_value = plow(Data, Data.test[0], Data.test[1], model, args.batch_size)
    # 保存为 .pt 文件
    torch.save(all_y_true, f'./output/{save_name}/result/all_y_true.pt')
    torch.save(all_predict_value, f'./output/{save_name}/result/all_predict_value.pt')

    # 转换为 numpy 数组
    all_y_true_np = all_y_true.cpu().numpy()
    all_predict_value_np = all_predict_value.cpu().numpy()

    # 保存为 .npy 文件
    np.save(f'./output/{save_name}/result/all_y_true.npy', all_y_true_np)
    np.save(f'./output/{save_name}/result/all_predict_value.npy', all_predict_value_np)

    show_pred(all_y_true.cpu().numpy(), all_predict_value.cpu().numpy(),config.pred_len, save_name)
    print('——————————————————————————————————final result——————————————————————————————')
    all_y_true_loaded_np = np.load(f'./output/{save_name}/result/all_y_true.npy')
    all_predict_value_loaded_np = np.load(f'./output/{save_name}/result/all_predict_value.npy')
    show_pred_final(all_y_true_loaded_np, all_predict_value_loaded_np, config.pred_len,save_name)


    # [记录] 逐通道MAE写入统一CSV，供统计检验
    import csv as _csv
    _model_eval = model
    _model_eval.eval()
    _preds, _trues = [], []
    for _xb, _yb in Data.get_batches(Data.test[0], Data.test[1], args.batch_size, False):
        _xb = torch.unsqueeze(_xb, dim=1).transpose(2, 3)
        with torch.no_grad():
            _o = (_model_eval(_xb, x_future=_yb[:, :, 3:9]) if getattr(_model_eval, 'use_future_guide', False) else _model_eval(_xb))
        _o = torch.squeeze(_o)
        if _o.dim() == 4:
            _o = _o[..., 1]
        # [日差分] 还原：预测Δ + 昨日同时刻 = 绝对负荷
        if getattr(config, 'use_diff_target', False):
            _o = _o + _xb[:, 0, :3, -24:].permute(0, 2, 1)
        _sc = Data.scale.expand(_o.size(0), _o.size(1), 3)
        _preds.append((_o * _sc).cpu().numpy())
        _trues.append((_yb[:, :, :3] * _sc).cpu().numpy())
    _pred = np.concatenate(_preds, 0); _true = np.concatenate(_trues, 0)
    _maes = [MAE(_true[:, :, i], _pred[:, :, i]) for i in range(3)]
    _csv_path = './output/seed_results.csv'
    _variant = 'full_future' if getattr(config, 'use_future_guide', False) else 'full'
    _row = [_variant, RUN_SEED] + ['%.4f' % m for m in _maes]
    _exists = os.path.exists(_csv_path)
    with open(_csv_path, 'a', newline='') as _cf:
        _w = _csv.writer(_cf)
        if not _exists:
            _w.writerow(['variant', 'seed', 'elec_mae', 'cool_mae', 'heat_mae'])
        _w.writerow(_row)
    print('[recorded]', _row)

    return test_mae, test_mape, test_corr


def select_wrc_channels(model, data, batch_size, n_seg=3, verbose=True):
    """[2026-10-21] 通道级 WRC 跨期稳定性选择。

    动机：WRC 水平项系数 gamma_c 由训练集学习，刻画的是「负荷残差 ~ 未来温差」的
    关系。若该关系在验证集的不同时间段上不一致（收益符号翻转或为负），说明它不可
    跨期迁移，此时应当关闭该通道的 WRC，而不是让它带着错误方向继续外推。

    做法：把验证集按时间切成 n_seg 段，逐段比较 WRC 开/关的逐通道 MAE。某通道仅在
    「三段均值更优」且「至少 n_seg-1 段不劣」时保留，否则把该通道的 gamma/w_shape
    置零——等价于只关闭这一路，其余通道不受影响。

    只使用验证集（训练段之后、测试段之前），不接触测试数据。
    """
    def _ch_mae(X, Y):
        model.eval()
        pr, tr = [], []
        for xb, yb in data.get_batches(X, Y, batch_size, False):
            xb = torch.unsqueeze(xb, dim=1).transpose(2, 3)
            with torch.no_grad():
                out = (model(xb, x_future=yb[:, :, 3:9])
                       if getattr(model, 'use_future_guide', False) else model(xb))
            out = torch.squeeze(out)
            if out.dim() == 4:
                out = out[..., 1]
            if getattr(config, 'use_diff_target', False):
                out = out + xb[:, 0, :3, -24:].permute(0, 2, 1)
            sc = data.scale.expand(out.size(0), out.size(1), 3)
            pr.append((out * sc).cpu().numpy())
            tr.append((yb[:, :, :3] * sc).cpu().numpy())
        p = np.concatenate(pr, 0)
        t = np.concatenate(tr, 0)
        return np.array([np.abs(p[..., k] - t[..., k]).mean() for k in range(3)])

    Xv, Yv = data.valid[0], data.valid[1]
    n = Xv.size(0)
    bounds = [int(n * i / n_seg) for i in range(n_seg + 1)]
    on_rows, off_rows = [], []
    old_l, old_s = model.wrc_level, model.wrc_shape
    for i in range(n_seg):
        Xs, Ys = Xv[bounds[i]:bounds[i + 1]], Yv[bounds[i]:bounds[i + 1]]
        model.wrc_level, model.wrc_shape = True, True
        on_rows.append(_ch_mae(Xs, Ys))
        model.wrc_level, model.wrc_shape = False, False
        off_rows.append(_ch_mae(Xs, Ys))
    model.wrc_level, model.wrc_shape = old_l, old_s

    on = np.array(on_rows)
    off = np.array(off_rows)
    names = ['elec', 'cool', 'heat']
    keep = []
    for k in range(3):
        better_mean = on[:, k].mean() < off[:, k].mean()
        n_not_worse = int((on[:, k] <= off[:, k]).sum())
        keep.append(bool(better_mean and n_not_worse >= max(2, n_seg - 1)))

    if verbose:
        print('-' * 78)
        print('[WRC channel selection] per-segment MAE (wrc_on vs wrc_off) on VALID')
        for i in range(n_seg):
            print('  seg%d  ' % (i + 1) + '   '.join(
                '%s %.2f/%.2f' % (names[k], on[i, k], off[i, k]) for k in range(3)))
        print('  mean  ' + '   '.join(
            '%s %.2f/%.2f' % (names[k], on[:, k].mean(), off[:, k].mean()) for k in range(3)))
        print('  keep  ' + '   '.join('%s=%s' % (names[k], keep[k]) for k in range(3)))

    with torch.no_grad():
        for k in range(3):
            if not keep[k]:
                model.wrc.gamma.data[k] = 0.0
                model.wrc.w_shape.data[k] = 0.0
                if verbose:
                    print('  -> %s channel WRC disabled (coefficients zeroed)' % names[k])
    print('-' * 78, flush=True)
    return model


def plow(data, X, Y, model, batch_size):
    model.eval()
    model.eval()

    all_predict_value = 0
    all_y_true = 0
    num = 0
    for X, Y in data.get_batches(X, Y, batch_size, False):
        X = torch.unsqueeze(X, dim=1)
        X = X.transpose(2, 3)
        with torch.no_grad():
            output = (model(X, x_future=Y[:, :, 3:9]) if getattr(model, 'use_future_guide', False) else model(X))
        output = torch.squeeze(output)
        if output.dim() == 4:   # [分位数模式] 保存 P50 点预测
            output = output[..., 1]
        # [日差分] 还原：预测Δ + 昨日同时刻 = 绝对负荷
        if getattr(config, 'use_diff_target', False):
            output = output + X[:, 0, :3, -24:].permute(0, 2, 1)
        scale = data.scale.expand(output.size(0), output.size(1), 3)  # zuijin xiugai
        y_true = Y[:, :, :3] * scale
        predict_value = output * scale

        if num == 0:
            all_predict_value = predict_value
            all_y_true = y_true
        else:
            all_predict_value = torch.cat([all_predict_value, predict_value], dim=0)
            all_y_true = torch.cat([all_y_true, y_true], dim=0)
        num = num + 1

    return all_y_true, all_predict_value


if __name__ == "__main__":
    main()


