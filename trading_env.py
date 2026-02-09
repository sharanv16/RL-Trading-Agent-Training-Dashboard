from __future__ import annotations

import numpy as np
import pandas as pd

try:
    import gymnasium as gym
    from gymnasium import spaces
except ImportError:  # fallback for older installs
    import gym  # type: ignore
    from gym import spaces  # type: ignore


class TradingEnv(gym.Env):
    """
    Single-asset trading environment designed to be learnable with RL:

    - **Observations**: a lookback window of engineered features (normalized) + position/cash fractions
    - **Actions**: discrete target allocations (0% / 50% / 100% long)
    - **Costs**: transaction fee on notional (fee_rate)
    - **Reward**: portfolio log-return (more stable than raw PnL)

    Note: This is still a simplified environment (no limit orders, no spread model, etc.).
    """

    # Default target allocations (richer discrete action space)
    DEFAULT_TARGETS = (0.0, 0.25, 0.5, 0.75, 1.0)
    TRADE_NAMES = {-1: "SELL", 0: "HOLD", 1: "BUY"}

    def __init__(
        self,
        df: pd.DataFrame,
        initial_balance: float = 10_000.0,
        lookback: int = 30,
        fee_rate: float = 0.0005,
        spread_rate: float = 0.0002,
        slippage_rate: float = 0.0001,
        risk_aversion: float = 0.0,
        targets: tuple[float, ...] | None = None,
        feature_stats: dict | None = None,
    ):
        super().__init__()

        self.initial_balance = float(initial_balance)
        self.lookback = int(lookback)
        self.fee_rate = float(fee_rate)
        self.spread_rate = float(spread_rate)
        self.slippage_rate = float(slippage_rate)
        self.risk_aversion = float(risk_aversion)
        self.targets = tuple(self.DEFAULT_TARGETS if targets is None else targets)

        if self.lookback < 2:
            raise ValueError("lookback must be >= 2")
        if self.fee_rate < 0:
            raise ValueError("fee_rate must be >= 0")
        if self.spread_rate < 0:
            raise ValueError("spread_rate must be >= 0")
        if self.slippage_rate < 0:
            raise ValueError("slippage_rate must be >= 0")
        if self.risk_aversion < 0:
            raise ValueError("risk_aversion must be >= 0")
        if len(self.targets) < 2:
            raise ValueError("targets must contain at least 2 allocations")
        if any((t < 0.0 or t > 1.0) for t in self.targets):
            raise ValueError("targets must be in [0, 1] (long-only)")

        # Action names derived from targets
        self.action_names = {i: f"TARGET_{int(round(t * 100))}%" for i, t in enumerate(self.targets)}

        feat_df = self._compute_features(df)
        if len(feat_df) < (self.lookback + 2):
            raise ValueError(
                f"Not enough data after feature engineering. Need at least {self.lookback + 2} rows."
            )

        # Keep dates (if df index is datetime-like this will be meaningful)
        self.dates = feat_df.index.to_numpy()

        self.feature_cols = [c for c in feat_df.columns if c != "Close"]
        raw_features = feat_df[self.feature_cols].to_numpy(dtype=np.float32)
        self.prices = feat_df["Close"].to_numpy(dtype=np.float64)
        self.n_steps = int(len(self.prices))

        # Normalize features (fit stats on this df unless provided)
        if feature_stats is None:
            mean = raw_features.mean(axis=0, dtype=np.float64)
            std = raw_features.std(axis=0, dtype=np.float64)
            std = np.maximum(std, 1e-6)
            self.feature_stats = {"mean": mean.tolist(), "std": std.tolist(), "cols": self.feature_cols}
        else:
            self.feature_stats = feature_stats
            mean = np.array(feature_stats["mean"], dtype=np.float64)
            std = np.maximum(np.array(feature_stats["std"], dtype=np.float64), 1e-6)

        self.features = ((raw_features.astype(np.float64) - mean) / std).astype(np.float32)

        # State
        self.balance = float(self.initial_balance)
        self.shares_held = 0
        self.current_step = self.lookback - 1
        self.prev_total_value = float(self.initial_balance)
        self.running_max_value = float(self.initial_balance)

        # Logging / analysis
        self.history = {
            "date": [],
            "step": [],
            "price": [],
            "exec_price": [],
            "spread_rate": [],
            "slippage_rate": [],
            "balance": [],
            "shares": [],
            "position_value": [],
            "position_frac": [],
            "total_value": [],
            "drawdown": [],
            "action": [],  # action index (target)
            "action_name": [],
            "target_alloc": [],
            "trade_shares": [],
            "trade_name": [],
            "trade_notional": [],
            "trade_fee": [],
            "reward": [],
        }

        self.action_space = spaces.Discrete(len(self.targets))
        obs_dim = self.lookback * len(self.feature_cols) + 2
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32)

    def reset(self, seed=None, options=None):
        if hasattr(super(), "reset"):
            super().reset(seed=seed)
        self.balance = float(self.initial_balance)
        self.shares_held = 0
        self.current_step = self.lookback - 1
        self.prev_total_value = float(self.initial_balance)
        self.running_max_value = float(self.initial_balance)
        for k in self.history:
            self.history[k].clear()
        obs = self._get_obs()
        return obs, {"total_value": self.prev_total_value}

    def _get_obs(self) -> np.ndarray:
        t = int(self.current_step)
        window = self.features[t - self.lookback + 1 : t + 1]  # (lookback, n_features)
        x = window.reshape(-1).astype(np.float32)

        price = float(self.prices[t])
        total_value = float(self.balance) + float(self.shares_held) * price
        if total_value <= 0:
            pos_frac = 0.0
            cash_frac = 0.0
        else:
            pos_frac = float(self.shares_held) * price / total_value
            cash_frac = float(self.balance) / total_value

        return np.concatenate([x, np.array([pos_frac, cash_frac], dtype=np.float32)])

    def step(self, action):
        action = int(action)
        action = int(np.clip(action, 0, len(self.targets) - 1))
        mid_price = float(self.prices[self.current_step])
        terminated = False
        truncated = False

        # Rebalance to target allocation
        total_value = float(self.balance) + float(self.shares_held) * mid_price
        target = float(self.targets[action])
        desired_shares = int((total_value * target) // max(mid_price, 1e-12))
        delta = int(desired_shares - self.shares_held)
        trade_shares = 0
        exec_price = float("nan")
        trade_notional = 0.0
        trade_fee = 0.0

        if delta > 0:
            # Buy at ask + slippage, pay fee on notional
            exec_price = mid_price * (1.0 + (self.spread_rate / 2.0) + self.slippage_rate)
            max_affordable = int(self.balance // (exec_price * (1.0 + self.fee_rate)))
            buy_shares = int(min(delta, max_affordable))
            if buy_shares > 0:
                trade_notional = float(buy_shares) * exec_price
                trade_fee = trade_notional * self.fee_rate
                self.balance -= trade_notional + trade_fee
                self.shares_held += buy_shares
                trade_shares = buy_shares
        elif delta < 0:
            # Sell at bid - slippage, pay fee on notional
            exec_price = mid_price * (1.0 - (self.spread_rate / 2.0) - self.slippage_rate)
            exec_price = max(exec_price, 1e-12)
            sell_shares = int(min(-delta, self.shares_held))
            if sell_shares > 0:
                trade_notional = float(sell_shares) * exec_price
                trade_fee = trade_notional * self.fee_rate
                self.balance += trade_notional - trade_fee
                self.shares_held -= sell_shares
                trade_shares = -sell_shares

        self.current_step += 1
        if self.current_step >= self.n_steps - 1:
            terminated = True
            self.current_step = self.n_steps - 1

        next_price = float(self.prices[self.current_step])
        next_total_value = float(self.balance) + float(self.shares_held) * next_price

        # Reward = log-return of portfolio value, with optional drawdown penalty
        logret = float(np.log(max(next_total_value, 1e-12) / max(self.prev_total_value, 1e-12)))
        self.running_max_value = max(self.running_max_value, next_total_value)
        drawdown = 1.0 - (next_total_value / max(self.running_max_value, 1e-12))  # in [0, 1)
        reward = float(logret - (self.risk_aversion * drawdown))
        self.prev_total_value = next_total_value

        obs = self._get_obs()
        info = {"total_value": next_total_value}

        # Logs
        self.history["date"].append(str(self.dates[int(self.current_step)]))
        self.history["step"].append(int(self.current_step))
        self.history["price"].append(float(next_price))
        self.history["exec_price"].append(float(exec_price) if np.isfinite(exec_price) else np.nan)
        self.history["spread_rate"].append(float(self.spread_rate))
        self.history["slippage_rate"].append(float(self.slippage_rate))
        self.history["balance"].append(float(self.balance))
        self.history["shares"].append(int(self.shares_held))
        position_value = float(self.shares_held) * next_price
        self.history["position_value"].append(position_value)
        self.history["position_frac"].append(float(position_value / max(next_total_value, 1e-12)))
        self.history["total_value"].append(float(next_total_value))
        self.history["drawdown"].append(float(drawdown))
        self.history["action"].append(int(action))
        self.history["action_name"].append(self.action_names.get(action, f"ACTION_{action}"))
        self.history["target_alloc"].append(float(target))
        self.history["trade_shares"].append(int(trade_shares))
        self.history["trade_name"].append(self.TRADE_NAMES.get(int(np.sign(trade_shares)), "HOLD"))
        self.history["trade_notional"].append(float(trade_notional))
        self.history["trade_fee"].append(float(trade_fee))
        self.history["reward"].append(float(reward))

        return obs, reward, terminated, truncated, info

    @staticmethod
    def _compute_features(df: pd.DataFrame) -> pd.DataFrame:
        """
        Compute engineered features from OHLCV-like data.

        Output includes:
        - Close (price)
        - ret1, logret
        - rolling vol, RSI, MA/EMA ratios, volume change
        """
        if "Close" not in df.columns:
            raise ValueError("DataFrame must include a 'Close' column.")

        x = df.copy()
        close = x["Close"].astype(float)
        volume = x["Volume"].astype(float) if "Volume" in x.columns else pd.Series(0.0, index=x.index)

        log_price = np.log(close.replace(0, np.nan)).replace([np.inf, -np.inf], np.nan).ffill().fillna(0.0)
        logret = log_price.diff().fillna(0.0)
        ret1 = close.pct_change().replace([np.inf, -np.inf], 0.0).fillna(0.0)

        def rsi(series: pd.Series, period: int = 14) -> pd.Series:
            delta = series.diff().fillna(0.0)
            gain = delta.clip(lower=0.0)
            loss = (-delta).clip(lower=0.0)
            avg_gain = gain.rolling(period).mean()
            avg_loss = loss.rolling(period).mean()
            rs = avg_gain / (avg_loss.replace(0.0, np.nan))
            out = 100.0 - (100.0 / (1.0 + rs))
            return out.fillna(50.0)

        sma10 = close.rolling(10).mean()
        sma20 = close.rolling(20).mean()
        ema10 = close.ewm(span=10, adjust=False).mean()
        vol10 = logret.rolling(10).std().fillna(0.0)
        vol20 = logret.rolling(20).std().fillna(0.0)
        rsi14 = rsi(close, 14)

        volchg = np.log(volume.replace(0, np.nan)).diff().replace([np.inf, -np.inf], 0.0).fillna(0.0)

        feat = pd.DataFrame(
            {
                "Close": close,
                "ret1": ret1,
                "logret": logret,
                "vol10": vol10,
                "vol20": vol20,
                "rsi14": (rsi14 - 50.0) / 50.0,  # roughly [-1, 1]
                "sma10_ratio": (close / sma10 - 1.0).replace([np.inf, -np.inf], 0.0).fillna(0.0),
                "sma20_ratio": (close / sma20 - 1.0).replace([np.inf, -np.inf], 0.0).fillna(0.0),
                "ema10_ratio": (close / ema10 - 1.0).replace([np.inf, -np.inf], 0.0).fillna(0.0),
                "volchg": volchg,
            },
            index=x.index,
        )

        return feat.replace([np.inf, -np.inf], 0.0).fillna(0.0)
