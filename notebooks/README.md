# Notebooks

These notebooks record the earlier stages of the project. They are kept as they were run, with
their outputs, so that they can be read without running them. The current pipeline is in
`src/cmapss_rul/` and `scripts/`. Jupyter is not part of `requirements.txt`, and the paths listed
below are the ones each notebook expected in its original folder.

## T7_Engine_RUL_Baseline.ipynb

Presentation 1: data understanding, preparation and an XGBoost baseline on 30-cycle windows of
FD001.

* Reads `train_FD001.txt`, `test_FD001.txt` and `RUL_FD001.txt` from the working directory and
  downloads missing files from a GitHub mirror.

## T7_Engine_RUL_Full_Comparison.ipynb

The earlier FD001 study: baselines, the XGBoost and LSTM searches and the three-seed test
comparison. It fixed the FD001 settings of those two models for Presentation 2.

* Same data files and download as the baseline notebook.
* The LSTM search results are stored in the notebook; `RUN_LSTM_GRID = True` runs the search again.
* Writes `results.json` (kept in `results/earlier_fd001_study/`) and four figures to the working
  directory.

## T7_Presentation2_Two_Datasets_Three_Models.ipynb

Presentation 2: XGBoost, LSTM and Transformer on FD001 and FD004, the tables and figures, the
bootstrap check and the global-scaling check.

| Expected path | In this repository |
|---|---|
| data files in `..` (or the working directory) | `data/raw/` after `make data` |
| `logs/` | `results/presentation2/logs/` |
| `models/*.pt` | `results/checkpoints/presentation2/networks/` |

* With `RETRAIN = False` it loads the saved network weights. XGBoost is fitted again when the
  notebook runs, so its numbers can differ on another platform.
* Writes its figures and `results_presentation2.json` (kept in `results/presentation2/`) to the
  working directory.
* The scripts it mentions under `code/` were the first version of the pipeline and are not part of
  this repository.
* One absolute folder path in a stored output was replaced by `<project folder>`.

## T7_Extension_Edge_Measurement.ipynb

Export of the seed-42 models to C, the check of the C code on a PC and the analysis of the
Raspberry Pi Pico logs.

| Expected path | In this repository |
|---|---|
| `edge_lib.py`, `host_check.c`, `pico_rul_bench/`, `pico_log_*.txt` | `hardware/pico/` |
| data files in `..` | `data/raw/` after `make data` |
| `../Presentation2/models/*.pt` | `results/checkpoints/presentation2/networks/` |
| `models/*.json` | `results/checkpoints/presentation2/xgboost/` |

The export and PC check can be repeated with `hardware/pico/export.py`.
