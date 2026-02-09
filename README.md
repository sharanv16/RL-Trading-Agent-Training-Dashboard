# Stock Predictions (RL Trading Agent)

This project trains and evaluates a simple **reinforcement learning (RL)** agent to trade a **single asset** using historical OHLCV data from **Yahoo Finance** (`yfinance`).

It includes:
- A custom Gymnasium-compatible trading environment (`TradingEnv`)
- A CLI script for training/evaluation (`agent.py`)
- A Streamlit dashboard to visualize training + performance (`app.py`)

> Educational project only. This is **not** financial advice.

---

## What the agent does

### Actions (discrete)
The agent chooses a **target portfolio allocation** each step:
- `TARGET_0%`  → 0% long (all cash)
- `TARGET_50%` → 50% long
- `TARGET_100%` → 100% long (fully invested)

Trades are executed to rebalance toward the target and include a configurable **transaction fee** (`fee_rate`).

### Observations (features)
Instead of using only price, the environment feeds a **lookback window** (e.g. last 30 days) of normalized features such as:
- returns / log returns
- rolling volatility
- RSI-like momentum
- moving-average / EMA ratios
- volume change (if volume is present)

### Reward
Reward is **portfolio log-return**, which is generally more stable for RL than raw PnL.

### Evaluation
Training uses a **train/test split** and evaluation is run on the **test period**.  
The benchmark “Buy & Hold” is also computed on the **same test period**.

---

## Setup

From the project folder:

```bash
pip install -r requirements.txt
```

---

## Run (Streamlit dashboard)

```bash
streamlit run .\app.py
```

Open the local URL Streamlit prints (usually `http://localhost:8501`).

The dashboard shows:
- Live training metrics (mean episode reward/length vs timesteps)
- Test performance: final value, buy&hold, outperformance, Sharpe (approx), max drawdown
- Evaluation charts: price + BUY/SELL markers and equity curve

---

## Run (CLI)

Example (SPY is a decent “mixed regime” dataset):

```bash
python .\agent.py --symbol SPY --start 2015-01-01 --end 2025-12-31 --timesteps 200000 --lookback 60 --fee-rate 0.0005 --train-split 0.8
```

Useful flags:
- `--timesteps`: training budget (bigger usually helps)
- `--lookback`: feature window length (30–60 is a reasonable start)
- `--fee-rate`: transaction fee per trade (e.g. 0.0005 = 5 bps)
- `--train-split`: fraction of data used for training (e.g. 0.8)

---

## Outputs / artifacts

After running:
- `trading_agent.zip`: saved trained model (Stable-Baselines3)
- `results.png`: equity curve plot from the CLI run
- `action_counts.csv`: one-row-per-run summary from `agent.py`
- `data_<SYMBOL>_<START>_<END>.csv`: cached data downloads

From Streamlit runs:
- `training_metrics.csv`: training logs for live charts
- `eval_summary.json`: evaluation metrics summary
- `eval_timeseries.csv`: step-by-step evaluation series (price/equity/actions/trades)

---

## Interpreting “outperformance”

`outperformance = agent_final_value - buy_and_hold_final_value` (on the **test** period).

- **Positive**: agent beat buy-and-hold
- **Negative**: agent underperformed buy-and-hold

---

## Tips to improve results

- Increase `--timesteps` substantially (e.g. 200k–1M+).
- Try different assets/date ranges (the Streamlit preset picker helps).
- Tune `lookback` and `fee_rate`.
- Use a tougher test regime (e.g. include crash periods).

---

## Files

- `dataset.py`: downloads/caches OHLCV from Yahoo Finance
- `trading_env.py`: `TradingEnv` (features, actions, costs, reward)
- `agent.py`: PPO training + test evaluation (CLI)
- `app.py`: Streamlit training dashboard

