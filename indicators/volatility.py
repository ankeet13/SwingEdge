"""
SwingEdge — Volatility Indicators
Bollinger Bands, ATR, Keltner Channels.
"""

import pandas as pd
import numpy as np
import sys, os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config.settings import BOLLINGER_PERIOD, BOLLINGER_STD, ATR_PERIOD


def add_bollinger_bands(df: pd.DataFrame) -> pd.DataFrame:
    """Calculate Bollinger Bands (20-period, 2 std dev)."""
    df = df.copy()
    df["BB_Mid"] = df["Close"].rolling(window=BOLLINGER_PERIOD).mean()
    bb_std = df["Close"].rolling(window=BOLLINGER_PERIOD).std()
    df["BB_Upper"] = df["BB_Mid"] + (BOLLINGER_STD * bb_std)
    df["BB_Lower"] = df["BB_Mid"] - (BOLLINGER_STD * bb_std)

    # Bandwidth — measures volatility expansion/contraction
    df["BB_Width"] = ((df["BB_Upper"] - df["BB_Lower"]) / df["BB_Mid"]) * 100

    # %B — where price sits within the bands (0 = lower, 1 = upper)
    df["BB_PctB"] = (df["Close"] - df["BB_Lower"]) / (df["BB_Upper"] - df["BB_Lower"])

    return df


def add_atr(df: pd.DataFrame, period: int = ATR_PERIOD) -> pd.DataFrame:
    """Calculate Average True Range — measures volatility in dollar terms."""
    df = df.copy()

    high_low = df["High"] - df["Low"]
    high_close = (df["High"] - df["Close"].shift(1)).abs()
    low_close = (df["Low"] - df["Close"].shift(1)).abs()

    true_range = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    df["ATR"] = true_range.ewm(alpha=1/period, min_periods=period, adjust=False).mean()

    # ATR as percentage of price — normalised volatility
    df["ATR_Pct"] = (df["ATR"] / df["Close"]) * 100

    return df


def add_keltner_channels(df: pd.DataFrame, ema_period: int = 20, atr_mult: float = 1.5) -> pd.DataFrame:
    """Calculate Keltner Channels (EMA ± ATR multiplier)."""
    df = df.copy()

    if "ATR" not in df.columns:
        df = add_atr(df)

    df["KC_Mid"] = df["Close"].ewm(span=ema_period, adjust=False).mean()
    df["KC_Upper"] = df["KC_Mid"] + (atr_mult * df["ATR"])
    df["KC_Lower"] = df["KC_Mid"] - (atr_mult * df["ATR"])

    return df


def detect_squeeze(df: pd.DataFrame) -> pd.DataFrame:
    """
    Detect Bollinger/Keltner squeeze — volatility compression
    that often precedes explosive moves.
    
    Squeeze ON:  Bollinger Bands inside Keltner Channels
    Squeeze OFF: Bollinger Bands expand outside Keltner Channels
    """
    df = df.copy()

    if "BB_Upper" not in df.columns:
        df = add_bollinger_bands(df)
    if "KC_Upper" not in df.columns:
        df = add_keltner_channels(df)

    df["Squeeze"] = (df["BB_Lower"] > df["KC_Lower"]) & (df["BB_Upper"] < df["KC_Upper"])

    # Squeeze just released — potential breakout
    df["Squeeze_Fire"] = (~df["Squeeze"]) & (df["Squeeze"].shift(1) == True)

    return df


def add_all_volatility(df: pd.DataFrame) -> pd.DataFrame:
    """Add all volatility indicators."""
    df = add_bollinger_bands(df)
    df = add_atr(df)
    df = add_keltner_channels(df)
    df = detect_squeeze(df)
    return df


def get_volatility_signal(df: pd.DataFrame) -> dict:
    """
    Evaluate current volatility conditions for swing entry.
    
    Returns:
        Dict with Bollinger signal, ATR info, squeeze status, score -1.0 to +1.0
    """
    if df.empty:
        return {"signal": 0, "detail": "No data"}

    latest = df.iloc[-1]
    prev = df.iloc[-2] if len(df) > 1 else latest

    bb_pctb = latest.get("BB_PctB", 0.5)
    bb_width = latest.get("BB_Width", 0)
    atr = latest.get("ATR", 0)
    atr_pct = latest.get("ATR_Pct", 0)
    squeeze = latest.get("Squeeze", False)
    squeeze_fire = latest.get("Squeeze_Fire", False)

    signals = []
    details = []

    # ── Bollinger Band Position ──
    if bb_pctb <= 0.05:
        signals.append(0.8)
        details.append(f"Price at lower Bollinger Band (%B: {bb_pctb:.2f}) — oversold bounce zone")
    elif bb_pctb >= 0.95:
        signals.append(-0.6)
        details.append(f"Price at upper Bollinger Band (%B: {bb_pctb:.2f}) — overextended")
    elif 0.3 <= bb_pctb <= 0.7:
        signals.append(0.1)
        details.append(f"Price mid-Bollinger range (%B: {bb_pctb:.2f})")
    else:
        signals.append(0.0)
        details.append(f"Bollinger %B: {bb_pctb:.2f}")

    # ── Squeeze Detection ──
    if squeeze_fire:
        signals.append(0.9)
        details.append("Squeeze FIRED — volatility breakout imminent!")
    elif squeeze:
        signals.append(0.5)
        details.append("Squeeze ON — volatility compressing, breakout building")
    else:
        signals.append(0.0)

    # ── ATR Context ──
    # High ATR% = volatile, needs wider stops but bigger potential
    if atr_pct > 4.0:
        details.append(f"High volatility (ATR {atr_pct:.1f}%) — wide stops needed")
    elif atr_pct < 1.5:
        details.append(f"Low volatility (ATR {atr_pct:.1f}%) — tight range")
    else:
        details.append(f"Moderate volatility (ATR {atr_pct:.1f}%)")

    avg_signal = round(np.mean(signals), 2) if signals else 0

    return {
        "signal": avg_signal,
        "bb_pctb": round(bb_pctb, 3) if not pd.isna(bb_pctb) else 0,
        "bb_width": round(bb_width, 2) if not pd.isna(bb_width) else 0,
        "atr": round(atr, 2) if not pd.isna(atr) else 0,
        "atr_pct": round(atr_pct, 2) if not pd.isna(atr_pct) else 0,
        "squeeze": bool(squeeze),
        "squeeze_fire": bool(squeeze_fire),
        "detail": " | ".join(details),
    }


# ──────────────────────────────────────────────
# Quick test
# ──────────────────────────────────────────────
if __name__ == "__main__":
    from data.fetcher import fetch_single
    from indicators.trend import add_moving_averages

    print("=" * 50)
    print("SwingEdge — Volatility Indicator Test")
    print("=" * 50)

    df = fetch_single("AAPL")
    df = add_moving_averages(df)
    df = add_all_volatility(df)

    latest = df.iloc[-1]
    print(f"\nAAPL Volatility Snapshot:")
    print(f"  Close:         ${latest['Close']:.2f}")
    print(f"  BB Upper:      ${latest['BB_Upper']:.2f}")
    print(f"  BB Mid:        ${latest['BB_Mid']:.2f}")
    print(f"  BB Lower:      ${latest['BB_Lower']:.2f}")
    print(f"  BB %B:         {latest['BB_PctB']:.3f}")
    print(f"  BB Width:      {latest['BB_Width']:.2f}%")
    print(f"  ATR:           ${latest['ATR']:.2f}")
    print(f"  ATR %:         {latest['ATR_Pct']:.2f}%")
    print(f"  Squeeze:       {latest['Squeeze']}")
    print(f"  Squeeze Fire:  {latest['Squeeze_Fire']}")

    signal = get_volatility_signal(df)
    print(f"\n  Volatility Signal:")
    for k, v in signal.items():
        print(f"    {k}: {v}")