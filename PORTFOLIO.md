# Portfolio Case Study — RNN Stock Forecaster

**Author:** Dr Nick  •  **Domain:** Time-series forecasting / quantitative analytics  •  **Stack:** TensorFlow · Keras · scikit-learn · yfinance · matplotlib

---

## Problem

Build the simplest credible neural time-series forecaster — start-to-finish, on a real public stock — so the *workflow* (rather than any specific architecture) is exercised end-to-end: data ingest → preprocessing → windowed dataset → model definition → training loop → evaluation → trained-model persistence → rolling multi-step forecast → chart-out → CSV-out. Use that workflow as the scaffold the next, more sophisticated model can drop into.

## Approach

Picked **Genting Berhad (KLSE)** as the subject — two years of daily closing prices (487 trading days). Built a deliberately minimal **SimpleRNN** (50 units, ReLU, single dense head, MSE loss) as the *baseline* model before reaching for LSTM, GRU, or Transformer variants. The point of the baseline is to make subsequent improvements measurable.

Implementation:

1. **`timeser.py`** — loads CSV, sorts by date, normalises with MinMaxScaler, builds 10-step sliding-window sequences, splits 80/20 *without shuffling* (essential for time-series), trains for 200 epochs, evaluates MSE on the held-out test set, plots actual vs predicted, saves `rnn_price_predictor.h5`.

2. **`predrnn.py`** — loads the trained model, takes the last 10 normalised closes, rolls forward one step at a time for 30 business days (each predicted price slots into the next input window), inverse-transforms back to price space, writes `forecast_output.csv`, plots history + forecast on a single chart.

3. **`stockdata.py`** — `yfinance` fetcher for NVDA 1-minute data (last 7 days, pre/post-market included). Sets up the next iteration: same RNN pipeline but on intraday data.

Removed hardcoded Windows paths so the scripts run anywhere. Override the data file with `STOCK_CSV=mystock.csv`.

## Result

A reproducible Keras pipeline that takes any daily-close CSV → trained `.h5` model → 30-day forward forecast. The trained model is small (~60 KB) and ships in the repo alongside its forecast output, so a reviewer can clone and inspect the prediction immediately without retraining.

## Engineering Highlights

- **Deliberate baseline.** Resisted the urge to start with LSTM. A SimpleRNN on a 10-step window is the right *first* model — establishes a measurable floor before more complex architectures can claim improvement.
- **Time-aware split.** `shuffle=False` in `train_test_split` — the most common silent bug in junior time-series code is using a shuffled split and getting suspiciously good metrics from data leakage.
- **Rolling multi-step forecast.** Each predicted price feeds the next input window, so the 30-day forecast genuinely uses only past information at every step.
- **Calendar-aware horizons.** Forecast dates advance via `pd.tseries.offsets.BDay` so weekends and holidays aren't predicted (a small but important production-realism touch).
- **Reproducible deployment artefacts.** Pre-trained `.h5` + matching `forecast_output.csv` ship in the repo — reviewer can verify the end state in 30 seconds, no GPU required.
- **Env-var configurable.** `STOCK_CSV=…` lets the same scripts retrain on any other daily-close CSV without code edits.

## Skills Demonstrated

End-to-end time-series ML lifecycle · TensorFlow / Keras `Sequential` API · sliding-window dataset construction · MinMaxScaler with inverse transform discipline · rolling multi-step forecast logic · trained-model persistence (`.h5`) · `yfinance` market-data ingest · matplotlib publication-quality plotting · reproducible, env-var-driven CLI tooling.

## Why It Matters for MDEC

Quantitative time-series forecasting is one of the highest-value ML application areas in the Malaysian digital economy — bank treasury, commodities trading, telco demand planning, energy load forecasting all run on this exact pattern. This project proves the lifecycle end-to-end on a real KLSE stock with public market data, ready to be slotted into a larger commercial use case.

---

*Source code, trained model, sample forecast, and full pipeline documentation are all in this repository. All data is public market data — no PII, no commercial confidentiality.*

**⚠️ This is not financial advice.** The model is a technical demonstration only.
