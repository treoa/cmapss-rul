# Inference cost on a Raspberry Pi Pico

The seed-42 Presentation 2 models (XGBoost, LSTM, Transformer) were exported to plain C and run on
a Raspberry Pi Pico (RP2040 at 200 MHz, no floating-point unit). The board replays the last window
of 10 test engines per dataset and times every prediction. Nothing is retrained, quantised or
simplified.

## Measured results

From `edge_measured.json` (1 KB = 1024 bytes). The last column is the largest difference between
the prediction on the board and the one in Python.

| Dataset | Model | Time per prediction (ms) | Model size (KB) | Largest difference (flights) |
|---|---|---|---|---|
| FD001 | XGBoost | 5.87 | 210.8 | 0.06423 |
| FD001 | LSTM | 9108.75 | 800.5 | 0.00004 |
| FD001 | Transformer | 1235.67 | 106.5 | 0.00002 |
| FD004 | XGBoost | 3.76 | 46.7 | 0.00000 |
| FD004 | LSTM | 11420.53 | 802.5 | 0.00004 |
| FD004 | Transformer | 5962.37 | 407.8 | 0.00005 |

The XGBoost time includes computing the window features. Limits: one board and one clock speed,
32-bit floats without an optimised library, replayed data instead of live sensors, and energy was
not measured. The 10 engines serve timing and agreement with Python; they are too few to judge
accuracy.

## Files

| File | Content |
|---|---|
| `export.py` | writes the C headers from the shipped checkpoints |
| `edge_lib.py` | data preparation, C export, operation counts, PC check and log parser used for the measurement |
| `pico_rul_bench/` | Arduino sketch and the inference code `src/rul_infer.h` |
| `host_check.c` | runs the same inference code on a PC |
| `pico_log_FD001.txt`, `pico_log_FD004.txt` | serial output of the board |
| `edge_measured.json` | board facts and timings parsed from the logs |
| `export_info.json` | model sizes, operation counts, Python test RMSE and replayed engines |
| `pc_check.json` | C against Python on every test engine, from the original run |

`edge_measured.json`, `export_info.json` and `pc_check.json` were written by the notebook
`notebooks/T7_Extension_Edge_Measurement.ipynb`.

## Reproduce

1. Download the data (`make data`) and write the headers, from the repository root:

   ```bash
   python hardware/pico/export.py --check
   ```

   The headers `fd00x_data.h`, `fd00x_xgb.h`, `fd00x_lstm.h` and `fd00x_trf.h` go to
   `pico_rul_bench/src/`. They are large generated files and are not committed. `--check` needs
   `gcc` (or the compiler that answers to that name) and compares the C predictions with Python on
   every test engine.

2. Open `pico_rul_bench/pico_rul_bench.ino` in the Arduino IDE with the Arduino-Pico core. Select
   the board "Raspberry Pi Pico" and Flash Size "2MB (no FS)".

3. Set `DATASET` to 1 (FD001) or 4 (FD004), upload, and open the Serial Monitor at 115200 baud.
   Save everything up to `#DONE` as `pico_log_FD001.txt` or `pico_log_FD004.txt`.

4. `edge_lib.parse_log(path)` returns the board facts, the per-engine rows and the summary rows
   of a log.

## Notes on exact agreement

* The model headers depend only on the checkpoints. The data headers also hold Python predictions,
  whose last digits can vary with the PyTorch build.
* A few FD001 windows give a feature that lies almost exactly on an XGBoost split threshold, so
  rounding decides the branch. Compilers that fuse multiply and add by default, such as Apple
  clang on arm64, move more engines across a threshold than in `pc_check.json`. Compiling
  `host_check.c` with `-ffp-contract=off` on such a machine gave the stored FD001 XGBoost values.
