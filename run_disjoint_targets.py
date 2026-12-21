"""Train an ASU 48 h control with disjoint targets across chronological splits."""

import argparse
import os
from pathlib import Path
import runpy
import sys


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--repo", required=True, type=Path)
parser.add_argument("--configuration", required=True, choices=("l0", "full"))
parser.add_argument("--seed", type=int, default=2020)
args = parser.parse_args()
repo = args.repo.resolve()
train = repo / "train.py"
data = repo / "data" / "dataset_input_jiuzheng.csv"
sys.path.insert(0, str(repo))

import util


class DisjointTargetLoader(util.DataLoaderS):
    def _split(self, train_end, valid_end, test_end):
        train_ends = range(self.P + self.h - 1, train_end)
        valid_ends = range(train_end + self.h - 1, valid_end)
        test_ends = range(valid_end + self.h - 1, test_end)
        for earlier, later in ((train_ends, valid_ends), (valid_ends, test_ends)):
            assert earlier and later and earlier[-1] + 1 == later[0] - self.h + 1
        self.train = self._batchify(train_ends, self.h)
        self.valid = self._batchify(valid_ends, self.h)
        self.test = self._batchify(test_ends, self.h)
        print(
            f"[disjoint targets] seed={args.seed} configuration={args.configuration} "
            f"train={len(train_ends)} valid={len(valid_ends)} test={len(test_ends)} "
            f"removed_validation={self.h - 1} removed_test={self.h - 1}",
            flush=True,
        )


util.DataLoaderS = DisjointTargetLoader
os.environ.update(
    RUN_MODULE="TimeMixer",
    RUN_NAME="TimeMixerPlus",
    RUN_SUFFIX=f"_disjoint_targets_{args.configuration}",
    SPLIT_TRAIN="0.6",
    SPLIT_VALID="0.1",
    WRC_CH_SELECT="0",
    WRC_REL="0",
    VARIANT="orig" if args.configuration == "l0" else "full",
)
sys.argv = [
    str(train),
    "--data", str(data),
    "--seed", str(args.seed),
    "--horizon", "48",
    "--loss", "l1",
    "--epochs", "60",
    "--batch_size", "256",
]
runpy.run_path(str(train), run_name="__main__")
