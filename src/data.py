"""S&P 500 daily percent log returns.

data/gspc.csv holds the full history from 1979-12-04 (the first return is 1980-01-02):
    date, close, ret      ret = 100 * log(close_t / close_{t-1})   (EJP 2003 units)

Experiments are restricted to MAIN_START onward. The EJP appendix comparison uses APPENDIX_START.
The restriction is applied at load time by the caller, not hidden in the file.

    python data.py fetch   # one-time download via yfinance (overwrites data/gspc.csv)
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA_FILE = ROOT / "data" / "gspc.csv"

MAIN_START = "2000-01-03"  # first return of the 2000-2020 experiments
APPENDIX_START = "1980-01-02"  # first return of the full history
EJP_END = "1999-12-31"  # end of EJP's 1980-1999 sample


def fetch(path: Path = DATA_FILE) -> None:
    """Download ^GSPC closes and write data/gspc.csv (run once, needs network)."""
    import yfinance as yf

    df = yf.download(
        "^GSPC", start="1979-12-01", end="2026-12-01", auto_adjust=False, progress=False
    )
    if df is None:
        raise RuntimeError("yfinance returned no data for ^GSPC")
    # yfinance may return a one-column frame (MultiIndex columns); flatten to a 1-D float array
    close = pd.Series(np.asarray(df["Close"], dtype=float).ravel(), index=df.index).dropna()
    log_close = pd.Series(np.log(close.to_numpy()), index=close.index)
    ret = 100.0 * log_close.diff()
    out = pd.DataFrame({"close": close, "ret": ret}).dropna()
    out.index.name = "date"
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, float_format="%.8g")


def load_returns(start: str = MAIN_START, end: str | None = None) -> pd.Series:
    """Daily percent log returns, indexed by date, inclusive of start and end."""
    df = pd.read_csv(DATA_FILE, index_col=0, parse_dates=True)
    return df["ret"].dropna().loc[start:end]


if __name__ == "__main__":
    if len(sys.argv) == 2 and sys.argv[1] == "fetch":
        fetch()
        print(f"wrote {DATA_FILE}")
    else:
        print(__doc__)
