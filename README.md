<p align="center">
  <img src="docs/banner.svg" alt="RNN Stock Forecaster — Keras SimpleRNN on KLSE daily close" width="100%">
</p>

# RNN Stock Forecaster

A small, end-to-end time-series forecasting project built on **TensorFlow / Keras**: trains a `SimpleRNN` on two years of Genting Berhad (KLSE) daily closing prices, then rolls the trained model forward to forecast the next 30 business days. Includes a yfinance-based intraday data fetcher (NVDA 1-min) for future minute-level extension, and a small `playground/` of sandbox scripts.

> **This is not financial advice.** The model is a self-contained demonstration of an end-to-end RNN time-series pipeline. The forecasts are *not* trading signals.

---

## Architecture

<p align="center">
  <img src="docs/architecture.svg" alt="Pipeline: CSV → window → SimpleRNN → 30-day rolling forecast" width="100%">
</p>

## Forecast Preview

<p align="center">
  <img src="docs/forecast-preview.svg" alt="2 years of history + 30-day forecast" width="100%">
</p>

---

## What's Inside

| File | Purpose |
|---|---|
| `timeser.py` | Trains the SimpleRNN (50 units, 10-step sliding window, 200 epochs, MSE loss) and saves `rnn_price_predictor.h5`. |
| `predrnn.py` | Loads the trained model and rolls it forward 30 business days, saving `forecast_output.csv`. |
| `stockdata.py` | Fetches NVIDIA 1-minute candles for the last 7 days via `yfinance`. |
| `rnn_price_predictor.h5` / `2rnn_price_predictor.h5` | Pre-trained Keras models (~60 KB each — ship straight in the repo). |
| `genm.csv` | Genting Berhad daily OHLCV, 2023-07 to 2025-07 (494 rows). |
| `genmfuture.csv` | Same period, close-price only (487 rows). |
| `nvda_1min_last7days.csv` | Sample NVDA 1-minute dataset (~4,762 rows). |
| `forecast_output.csv` | Saved 30-day forecast from the most recent training run. |
| `playground/` | Three unrelated sandbox scripts (PyTorch MNIST, TensorFlow MNIST, Stable Diffusion text-to-image) — kept for learning reference. |

## Model

```
tf.keras.Sequential([
    tf.keras.layers.SimpleRNN(50, activation='relu', input_shape=(10, 1)),
    tf.keras.layers.Dense(1)
])
```

- **Input:** 10 normalised consecutive closing prices.
- **Output:** the 11th closing price (normalised).
- **Loss:** MSE.
- **Optimiser:** Adam.
- **Training split:** 80% train / 20% test, no shuffle (time-series order preserved).
- **Normalisation:** MinMaxScaler on closing prices only.
- **Forecast horizon:** 30 business days, rolled forward one step at a time (each prediction feeds the next input window).

## Quick Start

```bash
git clone https://github.com/drnt2584/rnn-stock-forecaster.git
cd rnn-stock-forecaster

# 1. Set up Python env
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 2. Train (skip — a pre-trained model ships in the repo)
python timeser.py

# 3. Forecast next 30 business days
python predrnn.py
# → produces forecast_output.csv and a matplotlib chart
```

Use a different stock series:

```bash
STOCK_CSV=mystock.csv python timeser.py     # must have `date` + `price` columns
STOCK_CSV=mystock.csv python predrnn.py
```

Pull fresh NVDA tick data:

```bash
python stockdata.py     # writes nvda_1min_last7days.csv
```

## Why a SimpleRNN?

Started with the simplest recurrent architecture as the baseline before reaching for LSTM / GRU / Transformer. A 10-step window on a smooth daily series is short enough that vanishing-gradient issues don't bite, and the resulting model is ~60 KB — small, fast, and trivially redeployable.

---

## Notes

- **All data is public** (Genting on KLSE, NVDA on NASDAQ — both via `yfinance` for the latter). No PII or commercial-confidential data anywhere in this repo.
- **Hardcoded Windows paths removed.** Scripts now use relative paths; override with `STOCK_CSV` env var.
- See [`PORTFOLIO.md`](./PORTFOLIO.md) for the recruiter-facing case study.
