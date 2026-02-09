from __future__ import annotations

from pathlib import Path
from typing import Optional

import pandas as pd


def load_ohlcv(
    symbol: str = "SPY",
    start: str = "2015-01-01",
    end: str = "2025-12-31",
    cache_csv: str | None = None,
    force_download: bool = False,
) -> pd.DataFrame:
    """
    Load OHLCV data as a DataFrame indexed by date.

    - Uses `cache_csv` if it exists (unless `force_download=True`).
    - Downloads via yfinance otherwise, then caches to CSV.
    """
    if cache_csv is None:
        safe_symbol = symbol.replace("/", "-").replace("\\", "-").replace(":", "-")
        safe_start = start.replace(":", "-")
        safe_end = end.replace(":", "-")
        cache_csv = f"data_{safe_symbol}_{safe_start}_{safe_end}.csv"

    cache_path = Path(cache_csv)

    if cache_path.exists() and not force_download:
        df = pd.read_csv(cache_path, parse_dates=["Date"])
        if "Date" in df.columns:
            df = df.set_index("Date")
        return df[["Open", "High", "Low", "Close", "Volume"]].dropna()

    try:
        import yfinance as yf
    except ImportError as e:
        raise ImportError(
            "Missing dependency `yfinance`. Install it with: pip install yfinance"
        ) from e

    df = yf.download(symbol, start=start, end=end, auto_adjust=False, progress=False)
    if df is None or len(df) == 0:
        raise ValueError(f"No data returned for {symbol} between {start} and {end}.")

    # Some yfinance versions return a MultiIndex columns layout.
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    df = df[["Open", "High", "Low", "Close", "Volume"]].dropna()
    df.to_csv(cache_path, index=True, index_label="Date")
    return df


if __name__ == "__main__":
    data = load_ohlcv()
    print(data.head())
