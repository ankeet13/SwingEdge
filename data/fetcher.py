"""
SwingEdge — Data Fetcher
Pulls OHLCV data from Yahoo Finance via yfinance.
"""

import yfinance as yf
import pandas as pd
from datetime import datetime, timedelta
import sys
import os
from data.cache import price_cache

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config.settings import SWING_LOOKBACK_DAYS, INTRADAY_INTERVAL, SCAN_BATCH_SIZE


def fetch_single(ticker: str, period: str = "6mo", interval: str = "1d") -> pd.DataFrame:
    cache_key = f"{ticker}_{period}_{interval}"
    cached = price_cache.get(cache_key)
    if cached is not None:
        return cached

    try:
        stock = yf.Ticker(ticker)
        df = stock.history(period=period, interval=interval)

        if df.empty:
            print(f"  [WARN] No data for {ticker}")
            return pd.DataFrame()

        keep_cols = ["Open", "High", "Low", "Close", "Volume"]
        df = df[[c for c in keep_cols if c in df.columns]].copy()
        df.index = pd.to_datetime(df.index)
        df.index = df.index.tz_localize(None)
        df.dropna(inplace=True)
        df["Ticker"] = ticker

        price_cache.set(cache_key, df)
        return df

    except Exception as e:
        print(f"  [ERROR] Failed to fetch {ticker}: {e}")
        return pd.DataFrame()


def fetch_batch(tickers: list, period: str = "6mo", interval: str = "1d") -> dict:
    """
    Fetch OHLCV data for multiple tickers.

    Args:
        tickers:  List of ticker symbols.
        period:   Data period.
        interval: Candle interval.

    Returns:
        Dict of {ticker: DataFrame}. Failed tickers are excluded.
    """
    results = {}
    total = len(tickers)

    for i, ticker in enumerate(tickers, 1):
        print(f"  [{i}/{total}] Fetching {ticker}...")
        df = fetch_single(ticker, period=period, interval=interval)
        if not df.empty and len(df) >= 50:  # Need minimum 50 candles for indicators
            results[ticker] = df
        elif not df.empty:
            print(f"  [SKIP] {ticker} — only {len(df)} candles (need 50+)")

    print(f"\n  Fetched {len(results)}/{total} tickers successfully.")
    return results


def fetch_for_ml(ticker: str, period: str = "2y") -> pd.DataFrame:
    """
    Fetch extended history for ML training.
    Uses 2 years of daily data by default.
    """
    return fetch_single(ticker, period=period, interval="1d")


def get_current_price(ticker: str) -> dict:
    """
    Get the latest price info for a ticker.

    Returns:
        Dict with current price, change, volume, and market status.
    """
    try:
        stock = yf.Ticker(ticker)
        info = stock.fast_info

        return {
            "ticker": ticker,
            "price": round(info.last_price, 2) if hasattr(info, "last_price") else None,
            "prev_close": round(info.previous_close, 2) if hasattr(info, "previous_close") else None,
            "open": round(info.open, 2) if hasattr(info, "open") else None,
            "day_high": round(info.day_high, 2) if hasattr(info, "day_high") else None,
            "day_low": round(info.day_low, 2) if hasattr(info, "day_low") else None,
            "volume": info.last_volume if hasattr(info, "last_volume") else None,
            "market_cap": info.market_cap if hasattr(info, "market_cap") else None,
        }

    except Exception as e:
        print(f"  [ERROR] Price lookup failed for {ticker}: {e}")
        return {"ticker": ticker, "price": None}


# ──────────────────────────────────────────────
# Quick test
# ──────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 50)
    print("SwingEdge — Data Fetcher Test")
    print("=" * 50)

    # Test single fetch
    print("\n1. Fetching AAPL (6 months)...")
    df = fetch_single("AAPL")
    if not df.empty:
        print(f"   Rows: {len(df)}")
        print(f"   Date range: {df.index[0].date()} → {df.index[-1].date()}")
        print(f"   Latest close: ${df['Close'].iloc[-1]:.2f}")
        print(f"\n   Last 5 candles:")
        print(df.tail().to_string())

    # Test current price
    print("\n2. Current price lookup...")
    price = get_current_price("AAPL")
    for k, v in price.items():
        print(f"   {k}: {v}")

    # Test batch fetch (small sample)
    print("\n3. Batch fetch test (3 tickers)...")
    batch = fetch_batch(["MSFT", "BHP.AX", "INVALID_TICKER"])
    print(f"   Successful: {list(batch.keys())}")