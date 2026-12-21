# -*- coding: utf-8 -*-
"""
在已训练好的 TimeMixerPlus 上做“只改输入、不改权重”的推理扰动实验，
用于重画图14（ΔT 与水平误差）与图16（WRC 增益随温度偏置 δ）。

不训练、不改模型；只对 test 段的未来气象列做三种处理：
  base        原始输入（完美预报），作为对照
  bias δ      未来温度整体加 δ ℃（δ ∈ {-1.0, +0.5, +1.0, +1.5}）
  noise σ     未来温度逐时加独立高斯噪声（σ ∈ {0.5, 1.0, 1.5} ℃，重复 5 次取均值）
  persist     撤去未来气象：把输入末 h 步的 6 列气象平移到预测期

用法：
  python infer_perturb.py --run output/TimeMixerPlus_24_168_quantile_s2020 --horizon 24
  python infer_perturb.py --run output/TimeMixerPlus_base24_clean_24_168_quantile_s2020 --horizon 24 --tag base
输出：
  <out>/perturb_<tag>.csv      每行：mode,param,mae_e,mae_c,mae_h
  <out>/window_<tag>.npz       dT, level_err(3), mae_pred(3)  —— 图14 用
"""
import argparse, csv, importlib, os, sys

import numpy as np
import torch

from get_config import get_config
from util import DataLoaderS

DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
WEATHER = slice(3, 9)          # 6 列气象：temperature, dew_point, pressure, sea_pressure, wet_bulb, altimeter
TEMP = 3                       # temperature 在 12 列中的位置


def build(run_dir, horizon, seq_len, data_path, model_name):
    cfg = get_config(model_name)
    cfg.pred_len = horizon
    cfg.pred_in_len = horizon
    cfg.seq_len = seq_len
    Model = importlib.import_module(f"test_model.{model_name}").Model
    ckpt = os.path.join(run_dir, "model", "model_lnn.pt")
    obj = torch.load(ckpt, map_location=DEVICE, weights_only=False)
    if isinstance(obj, torch.nn.Module):          # 该仓库保存的是整个模型对象
        model = obj
    else:
        model = Model(cfg)
        model.load_state_dict(obj.get("state_dict", obj) if isinstance(obj, dict) else obj)
    model.to(DEVICE).eval()

    data = DataLoaderS(data_path, 0.6, 0.1, DEVICE, horizon, seq_len, 2)
    # 温度通道的归一化尺度：与 util.DataLoaderS 内部一致（训练段 max-abs）
    n_train = int(0.6 * data.n)
    temp_scale = float(np.max(np.abs(data.rawdat[:n_train, TEMP]))) or 1.0
    return cfg, model, data, temp_scale


def perturb(Y, X, mode, param, temp_scale, gen=None):
    """返回被扰动的 Y（拷贝）。δ/σ 以摄氏度给出，除以 temp_scale 变换到归一化空间。"""
    if mode == "base":
        return Y
    Y2 = Y.clone()
    if mode == "bias":
        Y2[:, :, TEMP] += param / temp_scale
    elif mode == "noise":
        noise = torch.randn(Y2[:, :, TEMP].shape, generator=gen, device=Y2.device)
        Y2[:, :, TEMP] += param / temp_scale * noise
    elif mode == "persist":
        h = Y2.shape[1]
        Y2[:, :, WEATHER] = X[:, -h:, WEATHER]
    else:
        raise ValueError(mode)
    return Y2


@torch.no_grad()
def evaluate(cfg, model, data, mode, param, temp_scale, batch=256, gen=None):
    X_all, Y_all = data.test
    H = Y_all.shape[1]
    mae = np.zeros(3)
    n = 0
    lvl = np.zeros(3)
    dT = []
    for X, Y in data.get_batches(X_all, Y_all, batch, False):
        Yp = perturb(Y, X, mode, param, temp_scale, gen)
        x = torch.unsqueeze(X, dim=1).transpose(2, 3)
        out = (model(x, x_future=Yp[:, :, WEATHER])
               if getattr(model, "use_future_guide", False) else model(x))
        out = torch.squeeze(out)
        if out.dim() == 4:
            out = out[..., 1]
        if getattr(cfg, "use_diff_target", False):
            out = out + X[:, 0, :3, -24:].permute(0, 2, 1)
        scale = data.scale.expand(out.size(0), out.size(1), 3)
        pred = out * scale
        true = Y[:, :, :3] * scale
        if mode == "base":
            print("[check] pred_mean", np.round(pred.mean(dim=(0, 1)).cpu().numpy(), 1),
                  "true_mean", np.round(true.mean(dim=(0, 1)).cpu().numpy(), 1),
                  "scale", np.round(data.scale.cpu().numpy(), 1))
        mae += (pred - true).abs().sum(dim=(0, 1)).cpu().numpy()
        lvl += (pred.mean(1) - true.mean(1)).abs().sum(0).cpu().numpy()
        # ΔT：预测期均温 − 输入末 24 h 均温（摄氏度）
        t_fut = Y[:, :, TEMP].mean(1) * temp_scale
        t_past = X[:, -24:, TEMP].mean(1) * temp_scale
        dT.append((t_fut - t_past).cpu().numpy())
        n += pred.size(0)
    return mae / (n * H), lvl / n, np.concatenate(dT)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="output/<run 目录>")
    ap.add_argument("--horizon", type=int, default=24)
    ap.add_argument("--seq_len", type=int, default=168)
    ap.add_argument("--data", default="./data/dataset_input_jiuzheng.csv")
    ap.add_argument("--model", default="TimeMixer")
    ap.add_argument("--tag", default="")
    ap.add_argument("--out", default="./perturb_out")
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--device", default="", help="cuda:0 / cpu，默认自动")
    ap.add_argument("--limit", type=int, default=0, help="只跑前 N 个测试窗口，用于快速自检")
    a = ap.parse_args()
    global DEVICE
    if a.device:
        DEVICE = torch.device(a.device)
    os.makedirs(a.out, exist_ok=True)
    tag = a.tag or os.path.basename(a.run.rstrip("/\\"))

    cfg, model, data, ts = build(a.run, a.horizon, a.seq_len, a.data, a.model)
    if a.limit:
        data.test = [data.test[0][:a.limit], data.test[1][:a.limit]]
    print(f"[build] run={a.run} horizon={a.horizon} temp_scale={ts:.2f} n_test={len(data.test[0])}")

    rows = []
    base_mae, base_lvl, dT = evaluate(cfg, model, data, "base", 0.0, ts, a.batch)
    rows.append(("base", 0.0, *base_mae))
    print("[base] MAE e/c/h = %.1f / %.1f / %.2f" % tuple(base_mae))

    for d in (-1.0, 0.5, 1.0, 1.5):
        m, l, _ = evaluate(cfg, model, data, "bias", d, ts, a.batch)
        rows.append(("bias", d, *m))
        print("[bias %+.1f] %.1f / %.1f / %.2f" % (d, *m))

    for s in (0.5, 1.0, 1.5):
        acc = np.zeros(3)
        for r in range(5):
            g = torch.Generator(device=DEVICE).manual_seed(1000 + r)
            m, _, _ = evaluate(cfg, model, data, "noise", s, ts, a.batch, gen=g)
            acc += m
        rows.append(("noise", s, *(acc / 5)))
        print("[noise %.1f] %.1f / %.1f / %.2f" % (s, *(acc / 5)))

    m, l, _ = evaluate(cfg, model, data, "persist", 0.0, ts, a.batch)
    rows.append(("persist", 0.0, *m))
    print("[persist] %.1f / %.1f / %.2f" % tuple(m))

    with open(os.path.join(a.out, f"perturb_{tag}.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["mode", "param", "mae_e", "mae_c", "mae_h"])
        for mode, p, e, c, h in rows:
            w.writerow([mode, p, "%.4f" % e, "%.4f" % c, "%.4f" % h])

    np.savez(os.path.join(a.out, f"window_{tag}.npz"), dT=dT, level_err=base_lvl, mae_pred=base_mae)
    print("saved ->", os.path.abspath(os.path.join(a.out, f"perturb_{tag}.csv")))


if __name__ == "__main__":
    main()
