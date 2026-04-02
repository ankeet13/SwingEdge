"""
SwingEdge — Trend Indicators
EMA, SMA, trend direction, and trend strength detection.
"""

import pandas as pd
import numpy as np
import sys, os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config.settings import EMA_FAST, EMA_MID, EMA_SLOW


def add_moving_averages(df: pd.DataFrame) -> pd.DataFrame:
    """Add EMA 20, 50, 200 and SMA 50, 200."""
    df = df.copy()
    df["EMA_20"] = df["Close"].ewm(span=EMA_FAST, adjust=False).mean()
    df["EMA_50"] = df["Close"].ewm(span=EMA_MID, adjust=False).mean()
    df["EMA_200"] = df["Close"].ewm(span=EMA_SLOW, adjust=False).mean()
    df["SMA_50"] = df["Close"].rolling(window=EMA_MID).mean()
    df["SMA_200"] = df["Close"].rolling(window=EMA_SLOW).mean()
    return df


def detect_trend(df: pd.DataFrame) -> pd.DataFrame:
    """
    Detect trend direction and strength.
    
    Trend Rules:
      STRONG UPTREND:   Price > EMA20 > EMA50 > EMA200 (perfect stack)
      UPTREND:          Price > EMA50 and EMA50 > EMA200
      DOWNTREND:        Price < EMA50 and EMA50 < EMA200
      STRONG DOWNTREND: Price < EMA20 < EMA50 < EMA200
      SIDEWAYS:         Everything else
    """
    df = df.copy()

    conditions = []
    labels = []

    # Strong uptrend — perfect EMA stack
    strong_up = (
        (df["Close"] > df["EMA_20"]) &
        (df["EMA_20"] > df["EMA_50"]) &
        (df["EMA_50"] > df["EMA_200"])
    )

    # Uptrend
    up = (
        (df["Close"] > df["EMA_50"]) &
        (df["EMA_50"] > df["EMA_200"]) &
        ~strong_up
    )

    # Strong downtrend — inverse stack
    strong_down = (
        (df["Close"] < df["EMA_20"]) &
        (df["EMA_20"] < df["EMA_50"]) &
        (df["EMA_50"] < df["EMA_200"])
    )

    # Downtrend
    down = (
        (df["Close"] < df["EMA_50"]) &
        (df["EMA_50"] < df["EMA_200"]) &
        ~strong_down
    )

    df["Trend"] = np.select(
        [strong_up, up, strong_down, down],
        ["STRONG_UP", "UP", "STRONG_DOWN", "DOWN"],
        default="SIDEWAYS"
    )

    # Trend strength score: -2 to +2
    df["Trend_Score"] = np.select(
        [strong_up, up, strong_down, down],
        [2, 1, -2, -1],
        default=0
    )

    # EMA slope — rate of change of EMA50 (momentum of the trend itself)
    df["EMA50_Slope"] = df["EMA_50"].pct_change(periods=5) * 100  # 5-day slope as %

    # Distance from EMA20 — how stretched price is from short-term mean
    df["Dist_EMA20_Pct"] = ((df["Close"] - df["EMA_20"]) / df["EMA_20"]) * 100

    return df


def get_trend_signal(df: pd.DataFrame) -> dict:
    """
    Get the current trend signal from the latest row.
    
    Returns:
        Dict with trend info and a signal score from -1.0 to +1.0
    """
    if df.empty:
        return {"signal": 0, "trend": "UNKNOWN", "detail": "No data"}

    latest = df.iloc[-1]
    trend = latest.get("Trend", "UNKNOWN")
    trend_score = latest.get("Trend_Score", 0)
    slope = latest.get("EMA50_Slope", 0)
    dist = latest.get("Dist_EMA20_Pct", 0)

    # Bullish signal for swing buy:
    #   Best = uptrend + price pulled back near EMA20 (not overextended)
    #   We WANT trend alignment but NOT chasing (dist < 3% above EMA20)
    if trend in ("STRONG_UP", "UP"):
        if -2.0 <= dist <= 3.0:
            # Pulled back to EMA in an uptrend = ideal entry zone
            signal = 1.0
            detail = f"Uptrend + price near EMA20 ({dist:+.1f}%). Ideal pullback zone."
        elif dist > 3.0:
            # Overextended — wait for pullback
            signal = 0.4
            detail = f"Uptrend but stretched {dist:+.1f}% above EMA20. Wait for pullback."
        else:
            signal = 0.6
            detail = f"Uptrend, price dipping below EMA20 ({dist:+.1f}%). Watch for support."
    elif trend in ("STRONG_DOWN", "DOWN"):
        signal = -1.0
        detail = f"Downtrend. Avoid longs. EMA50 slope: {slope:.2f}%"
    else:
        # Sideways — look for breakout
        if slope > 0.1:
            signal = 0.3
            detail = f"Sideways with slight upward EMA drift. Possible breakout forming."
        elif slope < -0.1:
            signal = -0.3
            detail = f"Sideways with downward EMA drift. Caution."
        else:
            signal = 0.0
            detail = f"Sideways/choppy. No clear direction."

    return {
        "signal": round(signal, 2),
        "trend": trend,
        "trend_score": trend_score,
        "ema50_slope": round(slope, 3) if not pd.isna(slope) else 0,
        "dist_ema20": round(dist, 2) if not pd.isna(dist) else 0,
        "detail": detail,
    }


# ──────────────────────────────────────────────
# Quick test
# ──────────────────────────────────────────────
if __name__ == "__main__":
    from data.fetcher import fetch_single

    print("=" * 50)
    print("SwingEdge — Trend Indicator Test")
    print("=" * 50)

    df = fetch_single("AAPL")
    df = add_moving_averages(df)
    df = detect_trend(df)

    print(f"\nLatest data for AAPL:")
    print(f"  Close:    ${df['Close'].iloc[-1]:.2f}")
    print(f"  EMA 20:   ${df['EMA_20'].iloc[-1]:.2f}")
    print(f"  EMA 50:   ${df['EMA_50'].iloc[-1]:.2f}")
    print(f"  EMA 200:  ${df['EMA_200'].iloc[-1]:.2f}")
    print(f"  Trend:    {df['Trend'].iloc[-1]}")

    signal = get_trend_signal(df)
    print(f"\n  Trend Signal:")
    for k, v in signal.items():
        print(f"    {k}: {v}")