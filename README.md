# Remaining useful life estimation on NASA C-MAPSS

This project predicts the remaining useful life (RUL) of simulated turbofan engines, in flights,
from their sensor histories. It compares three models on the NASA C-MAPSS data:

* XGBoost on window features (mean, standard deviation and slope of each sensor),
* a two-layer LSTM on raw sensor windows,
* a two-layer Transformer encoder on the same windows.

Sensors are scaled inside each flight condition (k-means on the three operating settings), RUL
labels are capped at 125, validation engines are held out by engine number, and each test engine
is scored on the window that ends at its last recorded flight.

Course project for CSCI 504 Data Mining, Nazarbayev University. Team: Nauryzbek Medetov,
Anuar Suleimenov, Zhalgasbek Bolatov.

## Repository layout

```
configs/         final settings, search grids and study definitions (YAML)
src/cmapss_rul/  data preparation, features, models, training, metrics, experiment tasks
scripts/         command line entry points; scripts/slurm/ for clusters
tests/           unit tests
notebooks/       notebooks of the earlier project stages, stored with their outputs
data/sample/     first three training and test engines of FD001 and FD004
results/         recorded results, logs, checkpoints, tables, figures, protocol addendum
hardware/pico/   inference cost measured on a Raspberry Pi Pico
report/          LaTeX source of the report
```

Downloaded data goes to `data/raw/` and new fits to `results/runs/`. Neither is committed. The
records of the fits behind the report are packed in `results/run_records.tar.gz`, and the
retrained final models in `results/checkpoints/retrained_final.tar.gz`.

## Setup

Python 3.12 is required. Versions are pinned in `requirements.txt`. On macOS, XGBoost also needs
the OpenMP runtime (`brew install libomp`). Building the report needs
[Tectonic](https://tectonic-typesetting.github.io/).

With pip, which creates `.venv` (set `BASE_PYTHON` if your interpreter is not called
`python3.12`):

```bash
make setup
source .venv/bin/activate
```

The default PyTorch wheel on Linux includes GPU libraries that this project does not use. To get
the smaller CPU build, create the environment by hand:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

With conda:

```bash
conda env create -f environment.yml
conda activate cmapss-rul
```

The Makefile uses `.venv/bin/python` if it exists and `python3` otherwise. Override it with
`make <target> PYTHON=/path/to/python`. For SLURM clusters, see
[below](#on-a-slurm-cluster).

To check an installation without downloading anything, fit tiny models on the committed sample:

```bash
make smoke
```

## Data

The data is NASA's Turbofan Engine Degradation Simulation Data Set (C-MAPSS), subsets FD001 to
FD004. Download it with:

```bash
make data
```

`scripts/download_data.py` fetches the files from
[NASA's public archive](https://phm-datasets.s3.amazonaws.com/NASA/6.+Turbofan+Engine+Degradation+Simulation+Data+Set.zip),
falls back to a GitHub mirror if that fails, and checks the number of engines in each subset.
Files are stored in `data/raw/`; set `CMAPSS_DATA_DIR` to use another folder.

Source: A. Saxena, K. Goebel, D. Simon and N. Eklund, "Damage Propagation Modeling for Aircraft
Engine Run-to-Failure Simulation", Proceedings of the 1st International Conference on Prognostics
and Health Management (PHM08), Denver, CO, 2008.

## Train and evaluate

Evaluate the shipped models on the FD001 and FD004 test engines:

```bash
make evaluate
```

This loads `results/checkpoints/presentation2/` (three seeds of each network and the seed-42
XGBoost models), writes `results/tables/checkpoint_test_metrics.csv`, and fails if a test RMSE
differs from the recorded value by more than 0.01.

Retrain the final settings (seeds 42, 43 and 44) from scratch:

```bash
make train WORKERS=4
```

Each fit writes one JSON file to `results/runs/` and its model to
`results/checkpoints/retrained/`. Fits that already have a result are skipped, so an interrupted
run can be restarted.

## Tables and figures from the recorded runs

Every table and figure of the report can be rebuilt without refitting:

```bash
make data
make unpack                      # restores results/runs/ and the retrained final models
make aggregate figures padding
make report                      # report/main.pdf
```

`make aggregate` rebuilds its tables exactly. `make padding` fits XGBoost again, so its numbers
move a little between platforms: on macOS arm64 the RMSE values differ from the committed Linux
ones by about 0.1 on the full test sets and up to 0.9 on the few short engines, and the same
remedy is chosen. `make unpack` overwrites files of the same name. Delete `results/runs/` before
retraining if you want every model fitted again.

## Running all experiments

The first stage has 1180 fits (searches, cross-validation, sensitivity and window studies, and the
retrained final models). The second stage scores on the test set the settings selected by the first
one, in up to 84 fits: a fit that stage 1 has already done is skipped.

### Locally

```bash
make experiments WORKERS=8   # stage 1, then stage 2
make aggregate               # results/runs -> results/tables
make padding                 # short-history check, needs the reproduce fits
make figures                 # figures and the report's table files
make report                  # report/main.pdf
```

On our cluster the 1,255 fits behind the report took about 158 core-hours on AMD EPYC 9684X
nodes (Python 3.12.13, PyTorch 2.15.0, XGBoost 3.4.1).

`python scripts/run.py --stage 1 --list` prints how many fits remain. A single group can be run
with `--experiment`: `reproduce`, `cv`, `sensitivity`, `windows`, `uniform_grid`,
`global_scaling_grid` or `rich_features_grid` in stage 1, and `uniform_final`,
`global_scaling_final`, `rich_features_final` or `matched_size_final` with `--stage 2`.

### On a SLURM cluster

Run these from the repository root on a login node. `setup_env.sh` needs
[uv](https://docs.astral.sh/uv/) and builds a CPU environment under `CMAPSS_ROOT`, where the data,
results, checkpoints and logs are also kept.

```bash
export CMAPSS_ROOT=/path/for/outputs
bash scripts/slurm/setup_env.sh
CMAPSS_DATA_DIR="$CMAPSS_ROOT/data/raw" "$CMAPSS_ROOT/env/bin/python" scripts/download_data.py
make slurm SHARDS=6
```

`make slurm` submits stage 1 as a job array and stage 2 as a job that starts after it succeeds.
The partition, QOS, account and resource lines in `scripts/slurm/stage.sbatch` are specific to our
cluster; change them for yours. When both stages have finished:

```bash
export CMAPSS_RUNS_DIR="$CMAPSS_ROOT/runs" CMAPSS_DATA_DIR="$CMAPSS_ROOT/data/raw"
make aggregate figures PYTHON="$CMAPSS_ROOT/env/bin/python"
```

## Presentation 2 results

Rules fixed before the runs: a deep model counts as a win only if its mean test RMSE is at least
15% below that of tuned XGBoost. Errors are in flights. Test RMSE of the three main models is the
mean and standard deviation over seeds 42, 43 and 44; MAE, NASA score and validation RMSE are
means. The NASA score sums an exponential penalty over the test engines that is steeper for late
predictions.

| Dataset | Model | Validation RMSE | Test RMSE | Test MAE | Test NASA score |
|---|---|---|---|---|---|
| FD001 | Mean-RUL predictor | 41.56 | 40.26 | 35.34 | 14,772 |
| FD001 | Linear regression | 13.26 | 14.01 | 10.73 | 306 |
| FD001 | XGBoost | 10.80 | 12.42 ± 0.08 | 9.16 | 261 |
| FD001 | LSTM | 10.67 | 13.23 ± 0.23 | 9.34 | 346 |
| FD001 | Transformer | 11.24 | 13.56 ± 0.04 | 9.65 | 339 |
| FD004 | Mean-RUL predictor | 42.11 | 43.65 | 37.81 | 79,002 |
| FD004 | Linear regression | 19.51 | 17.09 | 13.13 | 1,352 |
| FD004 | XGBoost | 16.08 | 15.06 ± 0.09 | 10.55 | 1,094 |
| FD004 | LSTM | 15.90 | 13.74 ± 0.18 | 9.97 | 878 |
| FD004 | Transformer | 15.56 | 13.23 ± 0.13 | 8.52 | 1,045 |

Neither network reached the 15% margin on either dataset. Gain over XGBoost in test RMSE (positive
means a lower error), with 95% intervals from a paired bootstrap over test engines:

| Dataset | Model | Gain over XGBoost | 95% interval |
|---|---|---|---|
| FD001 | LSTM | -6.6% | -19.2% to +5.3% |
| FD001 | Transformer | -9.2% | -21.3% to +3.3% |
| FD004 | LSTM | +8.8% | +0.7% to +16.6% |
| FD004 | Transformer | +12.2% | +4.0% to +21.0% |

With one global min-max scale per sensor on FD004 and the operating settings as extra inputs
(same model settings, not re-tuned, one seed for the networks), test RMSE was 29.36 for XGBoost,
16.63 for the LSTM and 14.71 for the Transformer.

Sources: `results/presentation2/results_presentation2.json`. The validation error of every setting
searched is in `results/presentation2/tuning_validation_errors_all_settings.csv`, tuning logs and
training histories are in `results/presentation2/logs/`, and the chosen settings are in
`configs/final.yaml`.

## Experiments added after Presentation 2

These are described in [`results/protocol_addendum.md`](results/protocol_addendum.md), written
before the runs started. They are exploratory and do not reopen the Presentation 2 verdict. In
every search the setting with the lowest validation RMSE wins, and test results are never used to
choose anything. Test runs report the mean and standard deviation over seeds 42, 43 and 44, and
the 15% margin is shown for comparison only.

| Experiment | Question and method | Tables in `results/tables/` |
|---|---|---|
| `reproduce` | Do the final settings retrain to the same numbers? Retrains them and scores the test set. | `reproduce_final.csv` |
| `cv` | Does 5-fold engine-grouped cross-validation of the Presentation 2 grids pick the same settings as the single split? Each fold holds back 15% of its training engines for early stopping. The test set is not touched. | `cv_search.csv` |
| `sensitivity` | How much does each fixed parameter move validation error? One factor at a time around the chosen setting on FD001 and FD004, on the same folds. | `sensitivity.csv` |
| `windows` | Does error keep falling with longer windows? Lengths 30 to 70 on FD001 and FD004, on the same folds, all scored from cycle 70. | `extended_windows.csv` |
| `uniform` | How does the ranking depend on flight conditions and fault modes? One grid and a hold-out split on all four subsets. | `uniform_grid.csv`, `uniform_final.csv` |
| `matched_size` | Does the ranking on FD002 and FD004 survive cutting the fit engines to 80? Settings come from `uniform`; each seed also draws the engines. | `matched_size_final.csv` |
| `global_scaling` | How large is the gap on FD002 and FD004 with global scaling when it is tuned again? Operating settings are added as inputs. | `global_scaling_grid.csv`, `global_scaling_final.csv` |
| `rich_features` | Does XGBoost close the gap with more window features? Adds minimum, maximum, last value, the mean of the last 10 cycles and its change from the first 10, on all four subsets. | `rich_features_grid.csv`, `rich_features_final.csv` |

`make aggregate` also writes `bootstrap.csv`, `bootstrap_transformer_vs_lstm.csv`,
`short_history_split.csv`, `error_by_rul_band.csv`, `label_cap_effect.csv` and
`run_summary.json`. `make padding` writes `padding_validation.csv`, `padding_test.csv` and
`padding_bootstrap.csv`.

### What they showed

* Cross-validation picks the same window as the single split for every dataset and model. Longer
  windows than the ones searched at Presentation 2 lower validation error further in most cases.
* On FD004, 20 of the 248 test engines are shorter than the 50-flight window. XGBoost's RMSE on
  them is 23.0 against about 8 for the networks. On the other 228 engines the gain of the
  retrained LSTM and Transformer over XGBoost falls from 9.4% and 12.2% to 1.0% and 4.2%, with
  95% intervals that include zero. FD002 shows the same pattern for the networks' lead.
* Training XGBoost on padded windows, with features over the recorded flights only, brings its
  error on the short engines down to 8.5 but raises it on the others (14.16 to 14.68).
* With global scaling instead of per-condition scaling, XGBoost's FD004 test RMSE is 28.6, and
  the networks lead by a wide margin.

## Further analyses

* `make business` compares a fixed service schedule with servicing when a shipped seed-42 model
  predicts few flights left, on the validation engines, and writes
  `results/business/policy_results.json`. It is a simulation on simulated engines against a simple
  baseline, not a forecast for airlines.
* [`hardware/pico/`](hardware/pico/README.md) holds the measurement of the three models on a
  Raspberry Pi Pico.
* [`notebooks/`](notebooks/README.md) holds the notebooks of the earlier stages.

## Reproducibility

* Seeds: final models use 42, 43 and 44; tuning uses 42. The hold-out split uses seed 42,
  cross-validation folds seed 0, k-means `random_state=0` and the bootstrap seed 0. PyTorch, NumPy
  and the batch order are seeded for every network fit.
* All fits run on CPU, with XGBoost `n_jobs=1` and one PyTorch thread per fit. The Makefile and the
  SLURM script also limit OpenMP, MKL and OpenBLAS to one thread.
* Fixed seeds do not make retraining identical across platforms or library versions. On macOS
  arm64, retraining the XGBoost models gave tree counts and test errors that differ from the stored
  ones, including with the pinned XGBoost version. The shipped checkpoints reproduce the recorded
  test errors (`make evaluate`).
* The stored Presentation 2 notebook was run with Python 3.13, PyTorch 2.15.0 and XGBoost 3.4.1.
* If a script segfaults on macOS while loading or running models, set `OMP_NUM_THREADS=1`. The
  `make` targets already do.

## Tests and code style

```bash
make test     # pytest
make lint     # ruff check and ruff format --check
make format
```

Tests that need the downloaded files are skipped when those are absent. The notebooks and
`hardware/pico/edge_lib.py` are kept as they were run and are excluded from linting.

## Data and code availability

The C-MAPSS data is publicly available from NASA (see [Data](#data)). The repository contains only
a small sample in `data/sample/`, written by `scripts/make_sample.py`. Code, configurations, run
records, result tables, figures and the trained checkpoints of the final models are in this
repository.
