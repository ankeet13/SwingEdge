"""
SwingEdge — Volume Indicators
Volume moving average, OBV, volume surge detection.
"""

import pandas as pd
import numpy as np
import sys, os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config.settings import VOLUME_AVG_PERIOD, VOLUME_SURGE_THRESHOLD


def add_volume_ma(df: pd.DataFrame) -> pd.DataFrame:
    """Add volume moving average and relative volume ratio."""
    df = df.copy()
    df["Vol_MA"] = df["Volume"].rolling(window=VOLUME_AVG_PERIOD).mean()
    df["Vol_Ratio"] = df["Volume"] / df["Vol_MA"]
    return df


def add_obv(df: pd.DataFrame) -> pd.DataFrame:
    """
    On-Balance Volume — cumulative volume that tracks buying/selling pressure.
    Volume is added on up days, subtracted on down days.
    """
    df = df.copy()
    price_change = df["Close"].diff()

    obv = pd.Series(0.0, index=df.index)
    obv = np.where(price_change > 0, df["Volume"],
           np.where(price_change < 0, -df["Volume"], 0))
    df["OBV"] = pd.Series(obv, index=df.index).cumsum()

    # OBV trend — slope of OBV over last 10 days
    df["OBV_Slope"] = df["OBV"].rolling(window=10).apply(
        lambda x: np.polyfit(range(len(x)), x, 1)[0] if len(x) == 10 else 0,
        raw=False
    )

    return df


def add_volume_price_trend(df: pd.DataFrame) -> pd.DataFrame:
    """
    Volume-Price Confirmation.
    Checks if volume supports the price move direction.
    
    Healthy move: price up + volume up (or price down + volume up for sells)
    Weak move:    price up + volume declining = likely to reverse
    """
    df = df.copy()

    price_change = df["Close"].pct_change()
    vol_change = df["Volume"].pct_change()

    # Confirmation: price and volume moving same direction
    df["Vol_Price_Confirm"] = np.where(
        (price_change > 0) & (vol_change > 0), "CONFIRMED_UP",
        np.where(
            (price_change < 0) & (vol_change > 0), "CONFIRMED_DOWN",
            np.where(
                (price_change > 0) & (vol_change < 0), "WEAK_UP",
                np.where(
                    (price_change < 0) & (vol_change < 0), "WEAK_DOWN",
                    "NEUTRAL"
                )
            )
        )
    )

    return df


def detect_volume_surge(df: pd.DataFrame) -> pd.DataFrame:
    """Flag days where volume is significantly above average."""
    df = df.copy()

    if "Vol_Ratio" not in df.columns:
        df = add_volume_ma(df)

    df["Vol_Surge"] = df["Vol_Ratio"] >= VOLUME_SURGE_THRESHOLD
    return df


def add_all_volume(df: pd.DataFrame) -> pd.DataFrame:
    """Add all volume indicators."""
    df = add_volume_ma(df)
    df = add_obv(df)
    df = add_volume_price_trend(df)
    df = detect_volume_surge(df)
    return df


def get_volume_signal(df: pd.DataFrame) -> dict:
    """
    Evaluate current volume conditions for swing entry.
    
    Returns:
        Dict with volume signal score from -1.0 to +1.0
    """
    if df.empty:
        return {"signal": 0, "detail": "No data"}

    latest = df.iloc[-1]
    prev = df.iloc[-2] if len(df) > 1 else latest

    vol_ratio = latest.get("Vol_Ratio", 1.0)
    obv_slope = latest.get("OBV_Slope", 0)
    vol_confirm = latest.get("Vol_Price_Confirm", "NEUTRAL")
    vol_surge = latest.get("Vol_Surge", False)

    signals = []
    details = []

    # ── Volume Ratio ──
    if vol_surge:
        signals.append(0.7)
        details.append(f"Volume surge detected ({vol_ratio:.1f}x average)")
    elif vol_ratio > 1.0:
        signals.append(0.3)
        details.append(f"Above-average volume ({vol_ratio:.1f}x)")
    else:
        signals.append(-0.1)
        details.append(f"Below-average volume ({vol_ratio:.1f}x) — weak conviction")

    # ── OBV Trend ──
    if obv_slope > 0:
        signals.append(0.5)
        details.append("OBV trending up — accumulation (buying pressure)")
    elif obv_slope < 0:
        signals.append(-0.5)
        details.append("OBV trending down — distribution (selling pressure)")
    else:
        signals.append(0.0)

    # ── Volume-Price Confirmation ──
    if vol_confirm == "CONFIRMED_UP":
        signals.append(0.6)
        details.append("Price up + volume up = healthy move")
    elif vol_confirm == "WEAK_UP":
        signals.append(-0.3)
        details.append("Price up but volume declining — suspect rally")
    elif vol_confirm == "CONFIRMED_DOWN":
        signals.append(-0.4)
        details.append("Price down + volume up = strong selling")
    elif vol_confirm == "WEAK_DOWN":
        signals.append(0.3)
        details.append("Price down but volume declining — sellers exhausting")
    else:
        signals.append(0.0)

    avg_signal = round(np.mean(signals), 2) if signals else 0

    return {
        "signal": avg_signal,
        "vol_ratio": round(vol_ratio, 2) if not pd.isna(vol_ratio) else 0,
        "obv_slope": round(obv_slope, 0) if not pd.isna(obv_slope) else 0,
        "vol_confirm": vol_confirm,
        "vol_surge": bool(vol_surge),
        "detail": " | ".join(details),
    }


# ──────────────────────────────────────────────
# Quick test
# ──────────────────────────────────────────────
if __name__ == "__main__":
    from data.fetcher import fetch_single
    from indicators.trend import add_moving_averages

    print("=" * 50)
    print("SwingEdge — Volume Indicator Test")
    print("=" * 50)

    df = fetch_single("AAPL")
    df = add_moving_averages(df)
    df = add_all_volume(df)

    latest = df.iloc[-1]
    print(f"\nAAPL Volume Snapshot:")
    print(f"  Volume:        {latest['Volume']:,.0f}")
    print(f"  Vol MA(20):    {latest['Vol_MA']:,.0f}")
    print(f"  Vol Ratio:     {latest['Vol_Ratio']:.2f}x")
    print(f"  OBV:           {latest['OBV']:,.0f}")
    print(f"  OBV Slope:     {latest['OBV_Slope']:,.0f}")
    print(f"  Vol-Price:     {latest['Vol_Price_Confirm']}")
    print(f"  Surge:         {latest['Vol_Surge']}")

    signal = get_volume_signal(df)
    print(f"\n  Volume Signal:")
    for k, v in signal.items():
        print(f"    {k}: {v}")