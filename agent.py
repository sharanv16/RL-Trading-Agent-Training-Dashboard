from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path
from typing import Tuple

import numpy as np

from dataset import load_ohlcv
from trading_env import TradingEnv


def train_and_evaluate(
    symbol: str = "SPY",
    start: str = "2015-01-01",
    end: str = "2025-12-31",
    total_timesteps: int = 50_000,
    initial_balance: float = 10_000.0,
    seed: int = 42,
    lookback: int = 30,
    fee_rate: float = 0.0005,
    spread_rate: float = 0.0002,
    slippage_rate: float = 0.0001,
    risk_aversion: float = 0.0,
    alloc_levels: int = 5,
    train_split: float = 0.8,
    plot: bool = True,
    show_plot: bool = False,
    plot_path: str = "results.png",
    summary_csv: str = "action_counts.csv",
) -> Tuple[float, float]:
    """Train PPO on train split and evaluate on test split."""
    np.random.seed(seed)
    os.environ.setdefault("PYTHONHASHSEED", str(seed))

    df = load_ohlcv(symbol=symbol, start=start, end=end, cache_csv=None)
    if not (0.5 <= float(train_split) <= 0.95):
        raise ValueError("train_split must be between 0.5 and 0.95")
    split_idx = int(len(df) * float(train_split))
    split_idx = max(split_idx, lookback + 5)
    split_idx = min(split_idx, len(df) - (lookback + 5))

    train_df = df.iloc[:split_idx].copy()
    test_df = df.iloc[max(0, split_idx - (lookback - 1)) :].copy()

    if int(alloc_levels) == 3:
        targets = (0.0, 0.5, 1.0)
    elif int(alloc_levels) == 5:
        targets = (0.0, 0.25, 0.5, 0.75, 1.0)
    else:
        raise ValueError("alloc_levels must be 3 or 5")

    env = TradingEnv(
        train_df,
        initial_balance=initial_balance,
        lookback=lookback,
        fee_rate=fee_rate,
        spread_rate=spread_rate,
        slippage_rate=slippage_rate,
        risk_aversion=risk_aversion,
        targets=targets,
        feature_stats=None,
    )

    model = None
    trained = False
    try:
        from stable_baselines3 import PPO  # type: ignore

        # Optional sanity-check (only if available)
        try:
            from stable_baselines3.common.env_checker import check_env  # type: ignore

            check_env(env, warn=True)
        except Exception:
            pass

        model = PPO(
            "MlpPolicy",
            env,
            verbose=1,
            device="cpu",
            learning_rate=3e-4,
            n_steps=2048,
            batch_size=64,
            n_epochs=10,
            gamma=0.99,
            gae_lambda=0.95,
            clip_range=0.2,
            seed=seed,
        )
        model.learn(total_timesteps=total_timesteps, progress_bar=True)
        model.save("trading_agent")
        trained = True
    except ImportError:
        print(
            "stable-baselines3 is not installed. Running evaluation with a random policy.\n"
            "To train a PPO agent, install dependencies:\n"
            "  pip install stable-baselines3 gymnasium yfinance pandas numpy matplotlib\n"
        )

    # --- Evaluate policy ---
    eval_env = TradingEnv(
        test_df,
        initial_balance=initial_balance,
        lookback=lookback,
        fee_rate=fee_rate,
        spread_rate=spread_rate,
        slippage_rate=slippage_rate,
        risk_aversion=risk_aversion,
        targets=targets,
        feature_stats=env.feature_stats,
    )

    obs, info = eval_env.reset(seed=seed)
    terminated = truncated = False
    while not (terminated or truncated):
        if model is None:
            action = eval_env.action_space.sample()
        else:
            action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = eval_env.step(int(action))

    final_value = float(info.get("total_value", eval_env.prev_total_value))

    # Buy & hold benchmark on the TEST period (from split point to end)
    first_price = float(df["Close"].iloc[split_idx])
    last_price = float(df["Close"].iloc[-1])
    bh_shares = int(initial_balance // first_price) if first_price > 0 else 0
    bh_cash = float(initial_balance) - float(bh_shares) * first_price
    buy_and_hold_final_value = bh_cash + float(bh_shares) * last_price

    # Trade counts from evaluation rollout (executed trades)
    trade_names = np.array(eval_env.history["trade_name"], dtype=str) if eval_env.history["trade_name"] else np.array([], dtype=str)
    holds = int(np.sum(trade_names == "HOLD"))
    buys = int(np.sum(trade_names == "BUY"))
    sells = int(np.sum(trade_names == "SELL"))

    # Performance metrics on test
    equity = np.array(eval_env.history["total_value"], dtype=np.float64)
    eq_ret = np.diff(equity) / np.maximum(equity[:-1], 1e-12)
    eq_ret = eq_ret[np.isfinite(eq_ret)]
    sharpe = float(np.sqrt(252.0) * (np.mean(eq_ret) / (np.std(eq_ret) + 1e-12))) if len(eq_ret) else float("nan")
    running_max = np.maximum.accumulate(equity) if len(equity) else np.array([1.0])
    drawdown = (equity / np.maximum(running_max, 1e-12)) - 1.0
    max_drawdown = float(np.min(drawdown)) if len(drawdown) else float("nan")

    print("\n=== Results ===")
    print(f"Symbol: {symbol}  Period: {start} -> {end}", flush=True)
    print(f"Final portfolio value: {final_value:,.2f}", flush=True)
    print(f"Buy & hold value:      {buy_and_hold_final_value:,.2f}", flush=True)
    print(f"Outperformance:        {final_value - buy_and_hold_final_value:,.2f}", flush=True)
    print(f"Sharpe (approx):       {sharpe:.2f}", flush=True)
    print(f"Max drawdown:          {max_drawdown:.2%}", flush=True)
    print(f"Trades (hold/buy/sell): {holds}/{buys}/{sells}", flush=True)

    # Write one-row CSV summary (append if file already exists)
    summary_path = Path(summary_csv)
    write_header = not summary_path.exists()
    with summary_path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "symbol",
                "start",
                "end",
                "timesteps",
                "seed",
                "initial_balance",
                "lookback",
                "fee_rate",
                "spread_rate",
                "slippage_rate",
                "risk_aversion",
                "alloc_levels",
                "train_split",
                "trained",
                "holds",
                "buys",
                "sells",
                "final_value",
                "buy_and_hold_final_value",
                "outperformance",
                "sharpe",
                "max_drawdown",
            ],
        )
        if write_header:
            writer.writeheader()
        writer.writerow(
            {
                "symbol": symbol,
                "start": start,
                "end": end,
                "timesteps": int(total_timesteps),
                "seed": int(seed),
                "initial_balance": float(initial_balance),
                "lookback": int(lookback),
                "fee_rate": float(fee_rate),
                "spread_rate": float(spread_rate),
                "slippage_rate": float(slippage_rate),
                "risk_aversion": float(risk_aversion),
                "alloc_levels": int(alloc_levels),
                "train_split": float(train_split),
                "trained": bool(trained),
                "holds": int(holds),
                "buys": int(buys),
                "sells": int(sells),
                "final_value": float(final_value),
                "buy_and_hold_final_value": float(buy_and_hold_final_value),
                "outperformance": float(final_value - buy_and_hold_final_value),
                "sharpe": float(sharpe),
                "max_drawdown": float(max_drawdown),
            }
        )
    print(f"Wrote action summary CSV to: {summary_path}", flush=True)

    # Plot equity curve if matplotlib is available
    if plot:
        try:
            import matplotlib.pyplot as plt  # type: ignore

            equity = np.array(eval_env.history["total_value"], dtype=np.float64)
            prices = np.array(eval_env.history["price"], dtype=np.float64)

            fig, ax1 = plt.subplots(figsize=(12, 6))
            ax1.plot(equity, label="Agent equity", color="tab:blue")
            ax1.set_ylabel("Portfolio value", color="tab:blue")
            ax1.tick_params(axis="y", labelcolor="tab:blue")

            ax2 = ax1.twinx()
            ax2.plot(prices, label="Close price", color="tab:orange", alpha=0.5)
            ax2.set_ylabel("Close price", color="tab:orange")
            ax2.tick_params(axis="y", labelcolor="tab:orange")

            fig.suptitle(f"Trading results: {symbol}")
            fig.tight_layout()

            fig.savefig(plot_path, dpi=150)
            print(f"Saved plot to: {plot_path}", flush=True)
            if show_plot:
                plt.show()
            plt.close(fig)
        except ImportError:
            print("matplotlib not installed; skipping plot.", flush=True)

    return final_value, buy_and_hold_final_value


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train/evaluate a simple trading RL agent.")
    parser.add_argument("--symbol", default="SPY")
    parser.add_argument("--start", default="2015-01-01")
    parser.add_argument("--end", default="2025-12-31")
    parser.add_argument("--timesteps", type=int, default=50_000)
    parser.add_argument("--initial-balance", type=float, default=10_000.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lookback", type=int, default=30)
    parser.add_argument("--fee-rate", type=float, default=0.0005)
    parser.add_argument("--spread-rate", type=float, default=0.0002)
    parser.add_argument("--slippage-rate", type=float, default=0.0001)
    parser.add_argument("--risk-aversion", type=float, default=0.0)
    parser.add_argument("--alloc-levels", type=int, default=5, choices=[3, 5])
    parser.add_argument("--train-split", type=float, default=0.8)
    parser.add_argument("--plot", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--show-plot", action="store_true", default=False)
    parser.add_argument("--plot-path", default="results.png")
    parser.add_argument("--summary-csv", default="action_counts.csv")
    args = parser.parse_args()

    train_and_evaluate(
        symbol=args.symbol,
        start=args.start,
        end=args.end,
        total_timesteps=args.timesteps,
        initial_balance=args.initial_balance,
        seed=args.seed,
        lookback=args.lookback,
        fee_rate=args.fee_rate,
        spread_rate=args.spread_rate,
        slippage_rate=args.slippage_rate,
        risk_aversion=args.risk_aversion,
        alloc_levels=args.alloc_levels,
        train_split=args.train_split,
        plot=args.plot,
        show_plot=args.show_plot,
        plot_path=args.plot_path,
        summary_csv=args.summary_csv,
    )
