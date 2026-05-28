# Push This Repo to github.com/drnt2584

Step-by-step for getting `rnn-stock-forecaster` onto your GitHub account.

> This repo has **no sensitive data** — Genting and NVDA prices are public market data — so unlike the casino and email repos there's nothing to gitignore beyond the usual IDE / Python noise.

---

## 0. Folder rename (recommended)

The local folder name (`stock_randomforestpredict`) is misleading — there's no Random Forest in the code, only an RNN. Rename it first so the local folder matches the GitHub repo name:

```bash
mv "/Users/drnt/AI/stock_randomforestpredict" "/Users/drnt/AI/rnn-stock-forecaster"
cd "/Users/drnt/AI/rnn-stock-forecaster"
```

(If you skip this, the rest still works — just keep using the old path.)

---

## 1. Create the empty repo on GitHub

1. Go to https://github.com/new (sign in as `drnt2584`).
2. Repository name: `rnn-stock-forecaster`
3. **Public**.
4. Don't tick README / .gitignore / license — you already have them.
5. Click **Create repository**.

---

## 2. Initialise locally

```bash
cd "/Users/drnt/AI/rnn-stock-forecaster"      # or the old path if you didn't rename
git init -b main
git add .
git status                                     # sanity check — should show README, scripts, CSVs, .h5 models, docs/
git commit -m "Initial commit: RNN stock forecaster — SimpleRNN baseline + 30-day rolling forecast"
```

---

## 3. Wire up the remote and push

```bash
git remote add origin https://github.com/drnt2584/rnn-stock-forecaster.git
git push -u origin main
```

When it asks:
- **Username:** `drnt2584`
- **Password:** paste your `ghp_...` PAT

Repo will be live at **https://github.com/drnt2584/rnn-stock-forecaster**.

---

## 4. Polish the repo page

On the GitHub repo page:

1. Click ⚙️ next to **About** in the right sidebar:
   - **Description:** `Time-series forecasting on KLSE / NASDAQ daily closes — Keras SimpleRNN baseline with 30-day rolling forecast.`
   - **Topics:** `time-series` · `tensorflow` · `keras` · `rnn` · `forecasting` · `stock-prediction` · `yfinance` · `klse` · `machine-learning`
2. Confirm README renders with the banner + architecture + forecast preview.
3. Pin to your profile.

---

## 5. The full portfolio link set for the MDEC officer

> **Profile:** https://github.com/drnt2584
>
> **Projects:**
> - https://github.com/drnt2584/ImgClass_Gender — cross-platform gender image classifier (SwiftUI + PyTorch/ONNX)
> - https://github.com/drnt2584/advanced_segment_clustering — casino customer analytics (HDBSCAN + migration scoring + Streamlit)
> - https://github.com/drnt2584/email-intent-classifier — 13-intent email classifier (5 model architectures)
> - https://github.com/drnt2584/rnn-stock-forecaster — RNN time-series forecaster

---

## Common snags

| Problem | Fix |
|---|---|
| `.h5` files won't push | They're tiny (~60 KB) — should be fine. If GitHub complains, you may have `.h5` in another global `.gitignore`. Force-add: `git add -f *.h5` |
| `data/MNIST/` shows up | It's gitignored via the `data/MNIST/` line. If it still appears, `rm -rf data/MNIST/` and re-add. |
| Want to nuke history and start over | `rm -rf .git && git init -b main` then redo from step 2. |
