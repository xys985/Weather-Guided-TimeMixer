"""Run one CPU epoch on synthetic inputs in an isolated temporary folder."""
from pathlib import Path
import os
import subprocess
import sys
import tempfile
import numpy as np

if __name__ == "__main__":
    repo = Path(__file__).resolve().parent
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        x = np.random.default_rng(42).uniform(1, 10, (1024, 12))
        data = root / "synthetic.csv"
        np.savetxt(data, x, delimiter=",", header=",".join(f"x{i}" for i in range(12)), comments="")
        env = dict(os.environ, MPLBACKEND="Agg", OMP_NUM_THREADS="2", MKL_NUM_THREADS="2",
                   PYTHONUTF8="1", VARIANT="full", RUN_NAME="TimeMixerPlus", RUN_MODULE="TimeMixer",
                   SPLIT_TRAIN="0.6", SPLIT_VALID="0.1", RUN_SUFFIX="_smoke")
        subprocess.run([sys.executable, str(repo / "train.py"), "--data", str(data),
                        "--horizon", "48", "--device", "cpu", "--loss", "l1",
                        "--epochs", "1", "--batch_size", "32"], cwd=root, env=env, check=True)
        pred = np.load(next(root.glob("output/*/result/all_predict_value.npy")))
        truth = np.load(next(root.glob("output/*/result/all_y_true.npy")))
        assert pred.shape == truth.shape and pred.shape[1:] == (48, 3)
        assert np.isfinite(pred).all()
        print("Synthetic CPU smoke test passed", pred.shape)
