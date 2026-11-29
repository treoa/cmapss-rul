# Pre-declaration for Presentation 2 (written before any new model was run)

Team T7 · CS504 Data Mining and Decision Support · written 14 Nov 2026

## Why this document exists
Presentation 2 requires (1) two similar but different datasets and (2) a Transformer/Mamba model next to the RNN and classical models. We fix the questions, the protocol and the pass/fail rules here, before running anything new, so the results cannot shape the rules.

## What is already known (not new)
On FD001: tuned XGBoost test RMSE 12.42 ± 0.08, tuned LSTM 13.24 ± 0.26 (3 seeds). The original hypothesis (LSTM beats XGBoost by at least 15 %) was **not supported** on FD001. That result stands and is not re-opened.

## New questions
- **Q1.** Does a deep model's advantage appear on a more complex dataset? FD004 has 6 operating regimes and 2 fault modes (FD001: 1 and 1) and about 2.5 times more engines.
- **Q2.** Does a Transformer do better than the LSTM and XGBoost on this task?

## Datasets
- FD001: 100 training / 100 test engines, 1 operating regime, 1 fault mode.
- FD004: about 250 training / 250 test engines, 6 operating regimes, 2 fault modes.

## Models
1. XGBoost on window features (mean, std, trend slope per sensor).
2. LSTM, 2 layers, on raw sensor windows.
3. Transformer encoder (new), on the same raw windows as the LSTM.

## Protocol (identical for all models and both datasets)
- Sensors that are constant within every operating regime are dropped.
- Min–max scaling fitted on training data only, **separately per operating regime** (regimes found by k-means on the three operating settings of the training data; FD001 has one regime, so its preprocessing is unchanged).
- RUL capped at 125. Sliding windows; engines shorter than the window are padded with their first row.
- 20 % of training engines held out **by engine ID** for validation (seed 42). All tuning uses validation engines only.
- Official test set: one prediction per engine at its last cycle, evaluated once per final model. 3 seeds (42, 43, 44), mean ± std.
- Metrics: RMSE (main), MAE, NASA score.

## Tuning budget (fixed in advance)
- FD001: XGBoost and LSTM keep their earlier tuned settings. Transformer: window {30, 40} × model width {32, 64}.
- FD004: XGBoost: window {30, 40, 50} × depth {4, 6, 8} × learning rate {0.03, 0.1}. LSTM: window {30, 40, 50} × hidden {64, 128}. Transformer: window {30, 40, 50} × width {32, 64}.
- Every model gets the same window options on a dataset (the FD001 study showed window length can fake a model advantage).

## Decision rules
- **R1 (Q1).** On FD004, a deep model (LSTM or Transformer) "wins" if its 3-seed mean test RMSE is **at least 15 % lower** than tuned XGBoost's.
- **R2 (Q2).** The same 15 % rule is applied to the Transformer against XGBoost on FD001.
- **R3.** Transformer vs LSTM is reported as a difference with its seed spread; no pass/fail threshold.

## How each outcome will be read
| outcome on FD004 | reading |
|---|---|
| a deep model wins by ≥ 15 % | deep models pay off only when the data is complex (several regimes and fault modes) |
| no deep model reaches 15 % | the simple model holds even on the hardest subset; the FD001 conclusion generalises |

Both outcomes will be reported as they come.
