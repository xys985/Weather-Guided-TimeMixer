"""Train one of the paired ASU weather-input controls in the current directory."""

import argparse
import os
from pathlib import Path
import runpy
import sys


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--repo", required=True, type=Path)
parser.add_argument("--weighting", required=True, choices=("static", "conditional"))
parser.add_argument("--seed", type=int, default=2020)
args = parser.parse_args()
repo = args.repo.resolve()
train = repo / "train.py"
data = repo / "data" / "dataset_input_jiuzheng.csv"
sys.path.insert(0, str(repo))

import get_config


original_get_config = get_config.get_config


def matched_weather_config(name):
    config = original_get_config(name)
    config.use_future_guide = True
    config.use_weather_response = True
    config.use_scale_weight = True
    config.use_context_weight = args.weighting == "conditional"
    config.use_weather_calib = False
    config.use_wrc_level = False
    config.use_wrc_shape = False
    print(
        f"[matched-weather] seed={args.seed} weighting={args.weighting} "
        "future_columns=4-9 weather_response=True WRC=False",
        flush=True,
    )
    return config


get_config.get_config = matched_weather_config
os.environ.update(
    VARIANT="base",
    RUN_MODULE="TimeMixer",
    RUN_NAME="TimeMixerPlus",
    RUN_SUFFIX=f"_matched_weather_{args.weighting}",
    SPLIT_TRAIN="0.6",
    SPLIT_VALID="0.1",
    WRC_CH_SELECT="0",
    WRC_REL="0",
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
