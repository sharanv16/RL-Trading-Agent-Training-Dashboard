from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd
import streamlit as st

from dataset import load_ohlcv
from trading_env import TradingEnv


STATUS_PATH = Path("training_status.json")
TRAIN_LOG_PATH = Path("training_metrics.csv")
EVAL_PATH = Path("eval_summary.json")
MODEL_PATH = Path("trading_agent.zip")


def _write_status(payload: Dict[str, Any]) -> None:
    STATUS_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _append_training_row(row: Dict[str, Any]) -> None:
    df = pd.DataFrame([row])
    header = not TRAIN_LOG_PATH.exists()
    df.to_csv(TRAIN_LOG_PATH, mode="a", header=header, index=False)


def _train_worker(
    symbol: str,
    start: str,
    end: str,
    total_timesteps: int,
    initial_balance: float,
    seed: int,
    lookback: int,
    fee_rate: float,
    spread_rate: float,
    slippage_rate: float,
    risk_aversion: float,
    alloc_levels: int,
    train_split: float,
) -> None:
    try:
        from stable_baselines3 import PPO  # type: ignore
        from stable_baselines3.common.callbacks import BaseCallback  # type: ignore
    except ImportError:
        _write_status(
            {
                "state": "error",
                "message": "Missing stable-baselines3. Run: pip install -r requirements.txt",
            }
        )
        return

    class _CSVCallback(BaseCallback):
        def __init__(self, log_every: int = 500):
            super().__init__()
            self.log_every = int(log_every)
            self.last_log = 0

        def _on_step(self) -> bool:
            # Log periodically without slowing training too much.
            if (self.num_timesteps - self.last_log) < self.log_every:
                return True
            self.last_log = int(self.num_timesteps)

            ep_rews = [ep.get("r") for ep in getattr(self.model, "ep_info_buffer", [])]
            ep_lens = [ep.get("l") for ep in getattr(self.model, "ep_info_buffer", [])]
            mean_ep_rew = float(np.mean(ep_rews)) if len(ep_rews) else float("nan")
            mean_ep_len = float(np.mean(ep_lens)) if len(ep_lens) else float("nan")

            _append_training_row(
                {
                    "timesteps": int(self.num_timesteps),
                    "mean_ep_reward": mean_ep_rew,
                    "mean_ep_length": mean_ep_len,
                }
            )
            _write_status(
                {
                    "state": "training",
                    "timesteps": int(self.num_timesteps),
                    "total_timesteps": int(total_timesteps),
                }
            )
            return True

    # Fresh logs
    for p in (STATUS_PATH, TRAIN_LOG_PATH, EVAL_PATH):
        if p.exists():
            p.unlink()

    _write_status({"state": "starting"})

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

    model = PPO(
        "MlpPolicy",
        env,
        verbose=0,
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

    _write_status({"state": "training", "timesteps": 0, "total_timesteps": int(total_timesteps)})
    model.learn(total_timesteps=int(total_timesteps), callback=_CSVCallback(log_every=500))
    model.save("trading_agent")
    _write_status({"state": "evaluating"})

    # --- Evaluate deterministically on test split ---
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
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = eval_env.step(int(action))

    final_value = float(info.get("total_value", eval_env.prev_total_value))

    # Buy & hold benchmark on the TEST period (from split point to end)
    first_price = float(df["Close"].iloc[split_idx])
    last_price = float(df["Close"].iloc[-1])
    bh_shares = int(initial_balance // first_price) if first_price > 0 else 0
    bh_cash = float(initial_balance) - float(bh_shares) * first_price
    buy_and_hold_final_value = bh_cash + float(bh_shares) * last_price

    # Trade counts based on executed trade (not target action)
    trade_names = np.array(eval_env.history["trade_name"], dtype=str) if eval_env.history["trade_name"] else np.array([], dtype=str)
    holds = int(np.sum(trade_names == "HOLD"))
    buys = int(np.sum(trade_names == "BUY"))
    sells = int(np.sum(trade_names == "SELL"))

    # Performance metrics on test (daily-ish)
    equity = np.array(eval_env.history["total_value"], dtype=np.float64)
    eq_ret = np.diff(equity) / np.maximum(equity[:-1], 1e-12)
    eq_ret = eq_ret[np.isfinite(eq_ret)]
    sharpe = float(np.sqrt(252.0) * (np.mean(eq_ret) / (np.std(eq_ret) + 1e-12))) if len(eq_ret) else float("nan")
    running_max = np.maximum.accumulate(equity) if len(equity) else np.array([1.0])
    drawdown = (equity / np.maximum(running_max, 1e-12)) - 1.0
    max_drawdown = float(np.min(drawdown)) if len(drawdown) else float("nan")

    EVAL_PATH.write_text(
        json.dumps(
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
                "train_rows": int(len(train_df)),
                "test_rows": int(len(test_df)),
                "final_value": float(final_value),
                "buy_and_hold_final_value": float(buy_and_hold_final_value),
                "outperformance": float(final_value - buy_and_hold_final_value),
                "sharpe": sharpe,
                "max_drawdown": max_drawdown,
                "holds": holds,
                "buys": buys,
                "sells": sells,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    # Save evaluation timeseries for plotting
    eval_df = pd.DataFrame(
        {
            "date": eval_env.history.get("date", []),
            "step": eval_env.history["step"],
            "price": eval_env.history["price"],
            "exec_price": eval_env.history.get("exec_price", []),
            "total_value": eval_env.history["total_value"],
            "drawdown": eval_env.history.get("drawdown", []),
            "action": eval_env.history["action"],
            "action_name": eval_env.history["action_name"],
            "target_alloc": eval_env.history.get("target_alloc", []),
            "trade_shares": eval_env.history["trade_shares"],
            "trade_name": eval_env.history["trade_name"],
            "trade_notional": eval_env.history.get("trade_notional", []),
            "trade_fee": eval_env.history.get("trade_fee", []),
            "reward": eval_env.history["reward"],
        }
    )
    eval_df.to_csv("eval_timeseries.csv", index=False)

    _write_status({"state": "done"})


def _get_status() -> Dict[str, Any]:
    if not STATUS_PATH.exists():
        return {"state": "idle"}
    try:
        return json.loads(STATUS_PATH.read_text(encoding="utf-8"))
    except Exception:
        return {"state": "unknown"}


st.set_page_config(page_title="RL Trading Agent", layout="wide")
st.title("RL Trading Agent Training Dashboard")

with st.sidebar:
    st.header("Run settings")
    presets = {
        "SPY (2015-2025) - mixed bull/bear": ("SPY", "2015-01-01", "2025-12-31"),
        "BTC (2017-2022) - boom/bust": ("BTC-USD", "2017-01-01", "2022-12-31"),
        "AAPL (2015-2025) - cycles": ("AAPL", "2015-01-01", "2025-12-31"),
        "Custom": (None, None, None),
    }
    preset_name = st.selectbox("Dataset preset", list(presets.keys()), index=0)
    preset_symbol, preset_start, preset_end = presets[preset_name]

    symbol_default = preset_symbol or st.session_state.get("symbol", "SPY")
    start_default = preset_start or st.session_state.get("start", "2015-01-01")
    end_default = preset_end or st.session_state.get("end", "2025-12-31")

    symbol = st.text_input("Symbol", value=symbol_default, key="symbol")
    c1, c2 = st.columns(2)
    with c1:
        start = st.text_input("Start", value=start_default, key="start")
    with c2:
        end = st.text_input("End", value=end_default, key="end")
    timesteps = st.number_input("Total timesteps", min_value=1_000, max_value=5_000_000, value=50_000, step=5_000)
    initial_balance = st.number_input("Initial balance", min_value=100.0, value=10_000.0, step=500.0)
    seed = st.number_input("Seed", min_value=0, max_value=2_000_000_000, value=42, step=1)
    lookback = st.slider("Lookback window (days)", min_value=10, max_value=120, value=30, step=5)
    fee_rate = st.number_input("Fee rate (per trade, e.g. 0.0005 = 5 bps)", min_value=0.0, max_value=0.01, value=0.0005, step=0.0001, format="%.4f")
    spread_rate = st.number_input("Bid/ask spread (fraction of price)", min_value=0.0, max_value=0.01, value=0.0002, step=0.0001, format="%.4f")
    slippage_rate = st.number_input("Slippage (fraction of price)", min_value=0.0, max_value=0.01, value=0.0001, step=0.0001, format="%.4f")
    risk_aversion = st.number_input("Risk penalty (drawdown aversion)", min_value=0.0, max_value=5.0, value=0.0, step=0.1, format="%.1f")
    alloc_levels = st.selectbox("Allocation levels", options=[3, 5], index=1, help="3 = (0, 50, 100%), 5 = (0, 25, 50, 75, 100%)")
    train_split = st.slider("Train split (%)", min_value=50, max_value=95, value=80, step=5) / 100.0

    start_btn = st.button("Start training", type="primary", use_container_width=True)
    refresh_rate = st.slider("Live refresh (seconds)", min_value=0.2, max_value=5.0, value=1.0, step=0.2)

status = _get_status()

if "train_thread" not in st.session_state:
    st.session_state.train_thread = None

if start_btn:
    if st.session_state.train_thread is not None and st.session_state.train_thread.is_alive():
        st.warning("Training is already running in this session.")
    else:
        t = threading.Thread(
            target=_train_worker,
            kwargs=dict(
                symbol=symbol,
                start=start,
                end=end,
                total_timesteps=int(timesteps),
                initial_balance=float(initial_balance),
                seed=int(seed),
                lookback=int(lookback),
                fee_rate=float(fee_rate),
                spread_rate=float(spread_rate),
                slippage_rate=float(slippage_rate),
                risk_aversion=float(risk_aversion),
                alloc_levels=int(alloc_levels),
                train_split=float(train_split),
            ),
            daemon=True,
        )
        st.session_state.train_thread = t
        t.start()
        time.sleep(0.1)
        status = _get_status()


top_left, top_right = st.columns([1.2, 1])
with top_left:
    st.subheader("Training progress")

    progress = 0.0
    if status.get("state") == "training":
        ts = float(status.get("timesteps", 0))
        total = float(status.get("total_timesteps", 1))
        progress = min(max(ts / max(total, 1.0), 0.0), 1.0)
    elif status.get("state") in ("evaluating", "done"):
        progress = 1.0
    st.progress(progress, text=f"State: {status.get('state', 'idle')}")

    if TRAIN_LOG_PATH.exists():
        train_df = pd.read_csv(TRAIN_LOG_PATH)
        if len(train_df):
            c1, c2, c3 = st.columns(3)
            c1.metric("Timesteps", f"{int(train_df['timesteps'].iloc[-1]):,}")
            c2.metric("Mean episode reward (recent)", f"{float(train_df['mean_ep_reward'].iloc[-1]):.4f}")
            c3.metric("Mean episode length (recent)", f"{float(train_df['mean_ep_length'].iloc[-1]):.1f}")

            st.line_chart(train_df.set_index("timesteps")[["mean_ep_reward"]], height=260)
            st.line_chart(train_df.set_index("timesteps")[["mean_ep_length"]], height=200)
        else:
            st.info("Waiting for first training metrics…")
    else:
        st.info("Start training to see live metrics.")

with top_right:
    st.subheader("Evaluation / performance")
    if EVAL_PATH.exists():
        eval_summary = json.loads(EVAL_PATH.read_text(encoding="utf-8"))
        c1, c2 = st.columns(2)
        c1.metric("Final value", f"{eval_summary['final_value']:,.2f}")
        c2.metric("Buy & hold", f"{eval_summary['buy_and_hold_final_value']:,.2f}")
        st.metric("Outperformance", f"{eval_summary['outperformance']:,.2f}")
        m1, m2 = st.columns(2)
        m1.metric("Sharpe (approx)", f"{eval_summary.get('sharpe', float('nan')):.2f}")
        m2.metric("Max drawdown", f"{eval_summary.get('max_drawdown', float('nan')):.2%}")
        st.caption(
            f"Settings: lookback={eval_summary.get('lookback')}  fee={eval_summary.get('fee_rate')}  "
            f"spread={eval_summary.get('spread_rate')}  slippage={eval_summary.get('slippage_rate')}  "
            f"risk_penalty={eval_summary.get('risk_aversion')}  alloc_levels={eval_summary.get('alloc_levels')}"
        )

        st.write("Actions during evaluation")
        a1, a2, a3 = st.columns(3)
        a1.metric("Holds", f"{eval_summary['holds']}")
        a2.metric("Buys", f"{eval_summary['buys']}")
        a3.metric("Sells", f"{eval_summary['sells']}")
    elif status.get("state") == "evaluating":
        st.info("Evaluating…")
    else:
        st.info("No evaluation yet.")

st.subheader("Equity curve vs price (evaluation)")
ts_path = Path("eval_timeseries.csv")
if ts_path.exists():
    ts_df = pd.read_csv(ts_path)
    if len(ts_df):
        try:
            import altair as alt  # type: ignore

            plot_df = ts_df.copy()
            if "date" in plot_df.columns:
                plot_df["date"] = pd.to_datetime(plot_df["date"], errors="coerce")
            else:
                plot_df["date"] = pd.NaT

            # Reconstruct shares and position fraction from executed trades
            if "trade_shares" in plot_df.columns:
                plot_df["shares_est"] = plot_df["trade_shares"].fillna(0).astype(int).cumsum()
            else:
                plot_df["shares_est"] = 0
            plot_df["pos_value_est"] = plot_df["shares_est"] * plot_df["price"]
            plot_df["pos_frac_est"] = plot_df["pos_value_est"] / plot_df["total_value"].replace(0, np.nan)
            plot_df["pos_frac_est"] = plot_df["pos_frac_est"].replace([np.inf, -np.inf], np.nan).fillna(0.0)

            # Target allocation from action index
            target_map = {0: 0.0, 1: 0.5, 2: 1.0}
            plot_df["target_alloc"] = plot_df["action"].map(lambda a: target_map.get(int(a), np.nan))

            # Buy & hold curve aligned to evaluation start
            init_bal = float(eval_summary["initial_balance"]) if EVAL_PATH.exists() else 10_000.0
            start_price = float(plot_df["price"].iloc[0])
            bh_shares = int(init_bal // start_price) if start_price > 0 else 0
            bh_cash = init_bal - bh_shares * start_price
            plot_df["bh_value"] = bh_cash + bh_shares * plot_df["price"]

            plot_df["agent_norm"] = plot_df["total_value"] / init_bal
            plot_df["bh_norm"] = plot_df["bh_value"] / init_bal

            running_max = plot_df["total_value"].cummax()
            plot_df["drawdown"] = (plot_df["total_value"] / running_max) - 1.0
            plot_df["drawdown"] = plot_df["drawdown"].replace([np.inf, -np.inf], np.nan).fillna(0.0)

            x_field = "date:T" if plot_df["date"].notna().any() else "step:Q"
            x_title = "Date" if x_field == "date:T" else "Step"

            base = alt.Chart(plot_df).encode(x=alt.X(x_field, title=x_title))

            tab1, tab2, tab3, tab4 = st.tabs(["Equity & Drawdown", "Trades & Exposure", "Returns", "Tables"])

            with tab1:
                equity_norm = (
                    alt.Chart(plot_df.melt(id_vars=["date", "step"], value_vars=["agent_norm", "bh_norm"], var_name="series", value_name="value"))
                    .mark_line()
                    .encode(
                        x=alt.X(x_field, title=x_title),
                        y=alt.Y("value:Q", title="Normalized value (start = 1.0)"),
                        color=alt.Color("series:N", title="Series", scale=alt.Scale(domain=["agent_norm", "bh_norm"], range=["#3B82F6", "#6B7280"])),
                        tooltip=[alt.Tooltip("value:Q", format=".4f"), "series:N"],
                    )
                    .properties(height=260)
                )
                dd = base.mark_area(color="#EF4444", opacity=0.35).encode(
                    y=alt.Y("drawdown:Q", title="Drawdown", axis=alt.Axis(format="%")),
                    tooltip=[alt.Tooltip("drawdown:Q", format=".2%")],
                ).properties(height=180)

                st.altair_chart(alt.vconcat(equity_norm, dd).resolve_scale(y="independent"), use_container_width=True)

            with tab2:
                price = base.mark_line(color="#F59E0B", opacity=0.7).encode(
                    y=alt.Y("price:Q", title="Close price"),
                    tooltip=["action_name", "trade_name", "trade_shares", alt.Tooltip("price:Q", format=".2f")],
                )
                buys = base.transform_filter(alt.datum.trade_name == "BUY").mark_point(
                    color="#10B981", size=60, filled=True, shape="triangle-up"
                ).encode(y="price:Q")
                sells = base.transform_filter(alt.datum.trade_name == "SELL").mark_point(
                    color="#EF4444", size=60, filled=True, shape="triangle-down"
                ).encode(y="price:Q")

                exposure = base.mark_line(color="#8B5CF6").encode(
                    y=alt.Y("pos_frac_est:Q", title="Exposure (position fraction)", axis=alt.Axis(format="%")),
                    tooltip=[alt.Tooltip("pos_frac_est:Q", format=".2%")],
                ).properties(height=200)
                target = base.mark_line(color="#111827", opacity=0.5, strokeDash=[4, 4]).encode(
                    y=alt.Y("target_alloc:Q", title="Target allocation", axis=alt.Axis(format="%")),
                    tooltip=[alt.Tooltip("target_alloc:Q", format=".0%")],
                ).properties(height=200)

                st.altair_chart(
                    alt.vconcat(
                        (price + buys + sells).properties(height=240),
                        (exposure + target).properties(height=220),
                    ).resolve_scale(y="independent"),
                    use_container_width=True,
                )

            with tab3:
                # Return distributions: agent vs buy&hold (aligned)
                agent_ret = plot_df["total_value"].pct_change().replace([np.inf, -np.inf], np.nan).dropna()
                bh_ret = plot_df["bh_value"].pct_change().replace([np.inf, -np.inf], np.nan).dropna()
                r = pd.concat(
                    [
                        pd.DataFrame({"ret": agent_ret.values, "series": "agent"}),
                        pd.DataFrame({"ret": bh_ret.values, "series": "buy_hold"}),
                    ],
                    ignore_index=True,
                )
                hist = (
                    alt.Chart(r)
                    .mark_bar(opacity=0.5)
                    .encode(
                        x=alt.X("ret:Q", bin=alt.Bin(maxbins=60), title="Step return"),
                        y=alt.Y("count():Q", title="Count"),
                        color=alt.Color("series:N", scale=alt.Scale(domain=["agent", "buy_hold"], range=["#3B82F6", "#6B7280"])),
                        tooltip=["series:N", "count():Q"],
                    )
                    .properties(height=260)
                )
                st.altair_chart(hist, use_container_width=True)

            with tab4:
                # Metrics table
                eq = plot_df["total_value"].to_numpy(dtype=np.float64)
                eq_ret = np.diff(eq) / np.maximum(eq[:-1], 1e-12)
                eq_ret = eq_ret[np.isfinite(eq_ret)]
                ann_ret = float(np.mean(eq_ret) * 252.0) if len(eq_ret) else float("nan")
                ann_vol = float(np.std(eq_ret) * np.sqrt(252.0)) if len(eq_ret) else float("nan")
                sharpe_local = float((ann_ret / (ann_vol + 1e-12))) if np.isfinite(ann_ret) and np.isfinite(ann_vol) else float("nan")
                dd_series = (eq / np.maximum.accumulate(eq)) - 1.0 if len(eq) else np.array([0.0])
                max_dd_local = float(np.min(dd_series)) if len(dd_series) else float("nan")

                metrics = pd.DataFrame(
                    [
                        {"metric": "Final value (agent)", "value": float(plot_df["total_value"].iloc[-1])},
                        {"metric": "Final value (buy&hold, aligned)", "value": float(plot_df["bh_value"].iloc[-1])},
                        {"metric": "Outperformance (aligned)", "value": float(plot_df["total_value"].iloc[-1] - plot_df["bh_value"].iloc[-1])},
                        {"metric": "Annualized return (approx)", "value": ann_ret},
                        {"metric": "Annualized volatility (approx)", "value": ann_vol},
                        {"metric": "Sharpe (approx)", "value": sharpe_local},
                        {"metric": "Max drawdown", "value": max_dd_local},
                        {"metric": "Buys (executed)", "value": int((plot_df["trade_name"] == "BUY").sum())},
                        {"metric": "Sells (executed)", "value": int((plot_df["trade_name"] == "SELL").sum())},
                    ]
                )
                st.dataframe(metrics, use_container_width=True, height=320)

                # Worst/best days
                table_df = plot_df[[c for c in ["date", "step", "price", "total_value", "bh_value"] if c in plot_df.columns]].copy()
                table_df["agent_ret"] = plot_df["total_value"].pct_change()
                table_df["bh_ret"] = plot_df["bh_value"].pct_change()

                worst = table_df.sort_values("agent_ret", ascending=True).head(10)
                best = table_df.sort_values("agent_ret", ascending=False).head(10)

                st.write("Worst 10 steps (agent returns)")
                st.dataframe(worst, use_container_width=True, height=260)
                st.write("Best 10 steps (agent returns)")
                st.dataframe(best, use_container_width=True, height=260)

        except Exception:
            chart_df = ts_df[["total_value", "price"]].copy()
            st.line_chart(chart_df, height=350)

        # Quick tail view (always useful)
        st.write("Latest evaluation rows")
        show_df = ts_df.copy()
        cols = [
            c
            for c in ["date", "step", "price", "action_name", "trade_name", "trade_shares", "total_value", "reward"]
            if c in show_df.columns
        ]
        st.dataframe(show_df[cols].tail(50), use_container_width=True, height=250)
else:
    st.caption("Once training finishes, this section will populate with the evaluation rollout.")

st.subheader("Artifacts")
art_cols = st.columns(4)
art_cols[0].write(f"- `data.csv`: {'✅' if Path('data.csv').exists() else '—'}")
art_cols[1].write(f"- `training_metrics.csv`: {'✅' if TRAIN_LOG_PATH.exists() else '—'}")
art_cols[2].write(f"- `eval_summary.json`: {'✅' if EVAL_PATH.exists() else '—'}")
art_cols[3].write(f"- `trading_agent.zip`: {'✅' if MODEL_PATH.exists() else '—'}")

if MODEL_PATH.exists():
    st.download_button(
        "Download trained model (.zip)",
        data=MODEL_PATH.read_bytes(),
        file_name="trading_agent.zip",
        mime="application/zip",
        use_container_width=True,
    )


# Live refresh while training
thread = st.session_state.train_thread
if thread is not None and thread.is_alive():
    time.sleep(float(refresh_rate))
    st.rerun()
