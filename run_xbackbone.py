"""跨骨干 + WRC 配对实验驱动。

配对定义：同一骨干、同步长、同种子，唯一差别是有无 WRC。
  WRC 开：test_model/<B>_WRC.py（比无 WRC 版多 6 个标量，零初始化）
  WRC 关：test_model/<B>.py

默认矩阵：2 个骨干 × 2 个步长（24/48 h）× 4 个种子 × 2 个配置 = 32 次训练。
步长默认与论文当前报告范围一致；要扩到 72/96 h 用 --horizons 显式指定。

并发：--workers N 同时跑 N 个进程。RTX 4060 8 GB 上单进程占用不足 1 GB，
N=3 约把 32 条的总耗时压到 30 分钟量级。

用法（工作目录 = 仓库根目录）：
  python run_xbackbone.py --dry-run                        # 只列计划
  python run_xbackbone.py --workers 3                      # 32 条并行执行
  python run_xbackbone.py --horizons 24,48,72,96 --workers 3
  python run_xbackbone.py --smoke                          # 冒烟：同骨干两臂各 1 条
  python run_xbackbone.py --only FITS --workers 2           # 只跑 FITS 两臂

完成判据：只认 logs/xbackbone/summary.csv 里已写入的行，不看目录是否存在。
train.py 在第 1 个 epoch 就写 all_predict_value.npy，中途被停的运行会留下
看起来完整的目录；若以目录为判据，会把欠拟合结果当正式结果跳过。

产物：
  output/<model>_<h>_168_quantile_s<seed>/
  logs/xbackbone/<同名>.log
  logs/xbackbone/summary.csv   （model,horizon,seed,mae_e,mae_c,mae_h,seconds）
"""

import csv
import os
import socket
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, "output")
LOGDIR = os.path.join(ROOT, "logs", "xbackbone")

HORIZONS = [24, 48]
SEEDS = [2020, 2021, 2022, 2023]
MODELS = ["PatchTST", "PatchTST_WRC", "FITS", "FITS_WRC"]

_LOCK = threading.Lock()


def dir_name(model, h, s):
    return "%s_%d_168_quantile_s%d" % (model, h, s)


def done_keys():
    """从 summary.csv 读取已完成的 (model,horizon,seed)。"""
    path = os.path.join(LOGDIR, "summary.csv")
    keys = set()
    if not os.path.exists(path):
        return keys
    with open(path, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            try:
                keys.add((row["model"], int(row["horizon"]), int(row["seed"])))
            except (KeyError, TypeError, ValueError):
                continue
    return keys


def has_dir(model, h, s):
    return os.path.exists(
        os.path.join(OUT, dir_name(model, h, s), "result", "all_predict_value.npy")
    )


def build_plan(horizons, only=None):
    done = done_keys()
    plan = []
    for model in MODELS:
        if only and only.lower() not in model.lower():
            continue
        for h in horizons:
            for s in SEEDS:
                if (model, h, s) in done:
                    continue
                plan.append((model, h, s))
    return plan


def read_mae(model, h, s):
    try:
        import numpy as np
    except Exception:
        return [None, None, None]
    p = os.path.join(OUT, dir_name(model, h, s), "result")
    fy = os.path.join(p, "all_y_true.npy")
    fp = os.path.join(p, "all_predict_value.npy")
    if not (os.path.exists(fy) and os.path.exists(fp)):
        return [None, None, None]
    y = np.load(fy)
    f = np.load(fp)
    m = abs(f - y).mean(axis=(0, 1))
    return [round(float(v), 4) for v in m]


def append_summary(row):
    path = os.path.join(LOGDIR, "summary.csv")
    with _LOCK:
        new = not os.path.exists(path)
        with open(path, "a", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            if new:
                w.writerow(["model", "horizon", "seed",
                            "mae_e", "mae_c", "mae_h", "seconds"])
            w.writerow(row)


def run_one(item, idx, total, env):
    model, h, s = item
    name = dir_name(model, h, s)
    logp = os.path.join(LOGDIR, name + ".log")
    cmd = [sys.executable, "train.py", "--model", model,
           "--horizon", str(h), "--seed", str(s)]
    tag = "[%d/%d]" % (idx, total)
    if has_dir(model, h, s):
        print("%s [warn] %s 目录已存在但未记录，将重跑并覆盖" % (tag, name), flush=True)
    print("%s start %s" % (tag, name), flush=True)
    t0 = time.time()
    with open(logp, "w", encoding="utf-8", errors="replace") as fh:
        fh.write(" ".join(cmd) + "\n")
        fh.flush()
        rc = subprocess.call(cmd, cwd=ROOT, env=env, stdout=fh,
                             stderr=subprocess.STDOUT)
    dt = time.time() - t0
    mae = read_mae(model, h, s)
    ok = rc == 0 and mae[0] is not None
    print("%s %s %s mae=%s %.0fs" % (tag, "ok  " if ok else "FAIL", name, mae, dt),
          flush=True)
    if ok:
        append_summary([model, h, s] + mae + [round(dt, 1)])
    return ok


def get_arg(name, default=None):
    for i, a in enumerate(sys.argv):
        if a == name and i + 1 < len(sys.argv):
            return sys.argv[i + 1]
    return default


def main():
    dry = "--dry-run" in sys.argv
    only = get_arg("--only")
    limit = int(get_arg("--limit", "0") or 0)
    workers = max(1, int(get_arg("--workers", "1") or 1))
    hz = get_arg("--horizons")
    horizons = [int(x) for x in hz.split(",")] if hz else list(HORIZONS)

    if "--smoke" in sys.argv:
        done = done_keys()
        plan = [x for x in [("PatchTST", 24, 2020), ("PatchTST_WRC", 24, 2020)]
                if x not in done]
    else:
        plan = build_plan(horizons, only=only)
    if limit:
        plan = plan[:limit]

    print("[plan] %d runs  horizons=%s  workers=%d  (%s)"
          % (len(plan), horizons, workers, "dry-run" if dry else "execute"))
    for model, h, s in plan:
        print("  -> %s" % dir_name(model, h, s))
    if dry or not plan:
        return 0

    # 单实例锁：绑定本地端口，进程退出后自动释放。
    # 防止同一配置被重复点击“运行”而叠加出十几路训练进程、耗尽内存。
    lock_sock = socket.socket()
    try:
        lock_sock.bind(("127.0.0.1", 50999))
        lock_sock.listen(1)
    except OSError:
        print("[abort] 已有另一个 run_xbackbone 在运行（本地端口 50999 被占用）。")
        print("        等它结束，或先关掉那个窗口，再重新启动本脚本。")
        return 2

    os.makedirs(LOGDIR, exist_ok=True)
    env = dict(os.environ)
    for k in ("VARIANT", "RUN_SUFFIX", "RUN_MODULE", "RUN_NAME"):
        env.pop(k, None)
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    env["OMP_NUM_THREADS"] = "2"      # 多进程时限制 CPU 线程，避免互相抢占
    env["MKL_NUM_THREADS"] = "2"

    total = len(plan)
    t0 = time.time()
    if workers == 1:
        for idx, item in enumerate(plan, 1):
            run_one(item, idx, total, env)
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            list(pool.map(lambda p: run_one(p[1], p[0], total, env),
                          list(enumerate(plan, 1))))
    print("\n[done] %d runs in %.0f min -> %s"
          % (total, (time.time() - t0) / 60, os.path.join(LOGDIR, "summary.csv")))
    return 0


if __name__ == "__main__":
    sys.exit(main())
