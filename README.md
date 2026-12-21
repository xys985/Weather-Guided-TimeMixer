# Weather-Guided TimeMixer

Research code for *Weather-Guided Multiscale Forecasting of Campus Energy Loads with Residual Calibration*.

The model combines three temporal scales using recent operating conditions and weather over the prediction window. A residual calibration module adjusts the forecast level and hourly profile separately. The campus experiments use observed weather over the horizon and therefore evaluate a retrospective setting.

## Quick test

Use Python 3.12 and a clean virtual environment. Install a matching PyTorch 2.2.2 build for your hardware. The test runs on CPU with synthetic inputs in a temporary directory.

```sh
python -m pip install -r requirements.txt
python smoke_test.py
```

The test trains for one epoch, reloads its own checkpoint and checks finite predictions of shape (308, 48, 3). Only load checkpoints you created or trust.

## Training and evaluation

Run from the repository root. The training script defaults to CUDA. Add `--device cpu` for CPU execution. Use a separate output suffix for each dataset and variant to avoid overwriting results.

```sh
python train.py --data data/dataset_input_jiuzheng.csv --horizon 48 --seed 2020 --epochs 60 --batch_size 256 --loss l1
```

The main ASU comparison pairs seeds 2020 through 2024 at 24 and 48 hours. The lookback is 168 hours. Chronological train, validation and test fractions are 0.6, 0.1 and 0.3. By default, the last target hour determines split membership. The output folder includes a model checkpoint and result arrays all_y_true.npy and all_predict_value.npy. The legacy folder name contains “quantile” even for point forecasts.

For ablations, set the environment variables VARIANT and RUN_SUFFIX before invoking the same command with explicit `--loss l1`. Use full for the proposed model, base to disable weather residual calibration, and orig for history-only static weights. Example in PowerShell:

```powershell
$env:VARIANT = 'base'
$env:RUN_SUFFIX = '_base48_clean'
python train.py --data data/dataset_input_jiuzheng.csv --horizon 48 --seed 2020 --epochs 60 --batch_size 256 --loss l1
Remove-Item Env:VARIANT, Env:RUN_SUFFIX
```

## Inputs

Supply your own authorized, processed hourly numeric CSV with one header row and 12 columns in this order:

1. Electricity
2. Cooling
3. Heating
4. Air temperature
5. Dew point
6. Station pressure
7. Sea-level pressure
8. Wet-bulb temperature
9. Altimeter setting
10. Cosine of day of year
11. Combined energy
12. Greenhouse gas emissions

Columns 1–3 are targets. Columns 4–9 provide the forecast-window weather inputs. Campus data and trained weights are excluded. The synthetic test cannot reproduce paper metrics.

## Implementation

- train.py handles training, validation and evaluation. get_config.py defines model options.
- test_model/TimeMixer.py implements conditional weighting and weather residual calibration.
- run_matched_weather.py and run_disjoint_targets.py implement ASU control experiments. Use --help for options.
- run_xbackbone.py runs calibration comparisons on FITS and PatchTST.
- infer_perturb.py tests weather perturbations.

The implementation builds on TimeMixer and includes third-party model and layer code. Retain the source attributions in individual files. No additional redistribution license is granted here.
