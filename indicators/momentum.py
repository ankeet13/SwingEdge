"""
SwingEdge — Momentum Indicators
RSI, MACD, Stochastic Oscillator.
"""

import pandas as pd
import numpy as np
import sys, os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config.settings import (
    RSI_PERIOD, RSI_OVERSOLD, RSI_OVERBOUGHT,
    MACD_FAST, MACD_SLOW, MACD_SIGNAL,
)


def add_rsi(df: pd.DataFrame, period: int = RSI_PERIOD) -> pd.DataFrame:
    """Calculate RSI (Relative Strength Index)."""
    df = df.copy()
    delta = df["Close"].diff()

    gain = delta.where(delta > 0, 0.0)
    loss = -delta.where(delta < 0, 0.0)

    avg_gain = gain.ewm(alpha=1/period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1/period, min_periods=period, adjust=False).mean()

    rs = avg_gain / avg_loss
    df["RSI"] = 100 - (100 / (1 + rs))

    # RSI zones
    df["RSI_Zone"] = np.select(
        [df["RSI"] <= RSI_OVERSOLD, df["RSI"] >= RSI_OVERBOUGHT],
        ["OVERSOLD", "OVERBOUGHT"],
        default="NEUTRAL"
    )

    return df


def add_macd(df: pd.DataFrame) -> pd.DataFrame:
    """Calculate MACD, Signal line, and Histogram."""
    df = df.copy()

    ema_fast = df["Close"].ewm(span=MACD_FAST, adjust=False).mean()
    ema_slow = df["Close"].ewm(span=MACD_SLOW, adjust=False).mean()

    df["MACD"] = ema_fast - ema_slow
    df["MACD_Signal"] = df["MACD"].ewm(span=MACD_SIGNAL, adjust=False).mean()
    df["MACD_Hist"] = df["MACD"] - df["MACD_Signal"]

    # Detect crossovers
    df["MACD_Cross"] = 0
    df.loc[
        (df["MACD"] > df["MACD_Signal"]) &
        (df["MACD"].shift(1) <= df["MACD_Signal"].shift(1)),
        "MACD_Cross"
    ] = 1  # Bullish cross

    df.loc[
        (df["MACD"] < df["MACD_Signal"]) &
        (df["MACD"].shift(1) >= df["MACD_Signal"].shift(1)),
        "MACD_Cross"
    ] = -1  # Bearish cross

    return df


def add_stochastic(df: pd.DataFrame, k_period: int = 14, d_period: int = 3) -> pd.DataFrame:
    """Calculate Stochastic Oscillator (%K and %D)."""
    df = df.copy()

    low_min = df["Low"].rolling(window=k_period).min()
    high_max = df["High"].rolling(window=k_period).max()

    df["Stoch_K"] = ((df["Close"] - low_min) / (high_max - low_min)) * 100
    df["Stoch_D"] = df["Stoch_K"].rolling(window=d_period).mean()

    return df


def add_rsi_divergence(df: pd.DataFrame, lookback: int = 14) -> pd.DataFrame:
    """
    Detect RSI divergence — a powerful reversal signal.
    
    Bullish divergence: Price makes lower low, RSI makes higher low
    Bearish divergence: Price makes higher high, RSI makes lower high
    """
    df = df.copy()
    df["RSI_Divergence"] = "NONE"

    if len(df) < lookback * 2:
        return df

    for i in range(lookback, len(df)):
        window_price = df["Close"].iloc[i - lookback:i + 1].values
        window_rsi = df["RSI"].iloc[i - lookback:i + 1].values

        if np.any(np.isnan(window_price)) or np.any(np.isnan(window_rsi)):
            continue

        # Compare start vs end of window
        price_start = window_price[0]
        price_end = window_price[-1]
        rsi_start = window_rsi[0]
        rsi_end = window_rsi[-1]

        # Bullish divergence: price lower low, RSI higher low
        if price_end < price_start and rsi_end > rsi_start:
            df.iloc[i, df.columns.get_loc("RSI_Divergence")] = "BULLISH"
        # Bearish divergence: price higher high, RSI lower high
        elif price_end > price_start and rsi_end < rsi_start:
            df.iloc[i, df.columns.get_loc("RSI_Divergence")] = "BEARISH"

    return df


def add_all_momentum(df: pd.DataFrame) -> pd.DataFrame:
    """Add all momentum indicators to the dataframe."""
    df = add_rsi(df)
    df = add_macd(df)
    df = add_stochastic(df)
    df = add_rsi_divergence(df)
    return df


def get_momentum_signal(df: pd.DataFrame) -> dict:
    """
    Evaluate current momentum for swing entry.
    
    Returns:
        Dict with RSI signal, MACD signal, combined score from -1.0 to +1.0
    """
    if df.empty:
        return {"signal": 0, "detail": "No data"}

    latest = df.iloc[-1]
    prev = df.iloc[-2] if len(df) > 1 else latest

    rsi = latest.get("RSI", 50)
    rsi_zone = latest.get("RSI_Zone", "NEUTRAL")
    macd_hist = latest.get("MACD_Hist", 0)
    macd_cross = latest.get("MACD_Cross", 0)
    stoch_k = latest.get("Stoch_K", 50)
    stoch_d = latest.get("Stoch_D", 50)
    divergence = latest.get("RSI_Divergence", "NONE")

    signals = []
    details = []

    # ── RSI Signal ──
    if rsi_zone == "OVERSOLD":
        signals.append(0.8)
        details.append(f"RSI oversold at {rsi:.1f} — bounce potential")
    elif rsi_zone == "OVERBOUGHT":
        signals.append(-0.6)
        details.append(f"RSI overbought at {rsi:.1f} — exhaustion risk")
    elif 40 <= rsi <= 60:
        signals.append(0.2)
        details.append(f"RSI neutral at {rsi:.1f}")
    else:
        signals.append(0.0)
        details.append(f"RSI at {rsi:.1f}")

    # ── MACD Signal ──
    if macd_cross == 1:
        signals.append(1.0)
        details.append("MACD bullish crossover — strong buy signal")
    elif macd_cross == -1:
        signals.append(-1.0)
        details.append("MACD bearish crossover — sell signal")
    elif macd_hist > 0 and macd_hist > prev.get("MACD_Hist", 0):
        signals.append(0.5)
        details.append("MACD histogram expanding bullish")
    elif macd_hist < 0 and macd_hist < prev.get("MACD_Hist", 0):
        signals.append(-0.5)
        details.append("MACD histogram expanding bearish")
    else:
        signals.append(0.0)
        details.append(f"MACD histogram: {macd_hist:.3f}")

    # ── Stochastic Signal ──
    if stoch_k < 20 and stoch_k > stoch_d:
        signals.append(0.6)
        details.append(f"Stochastic oversold + turning up ({stoch_k:.1f})")
    elif stoch_k > 80 and stoch_k < stoch_d:
        signals.append(-0.6)
        details.append(f"Stochastic overbought + turning down ({stoch_k:.1f})")
    else:
        signals.append(0.0)

    # ── Divergence Signal (high value) ──
    if divergence == "BULLISH":
        signals.append(0.9)
        details.append("RSI bullish divergence detected — reversal likely")
    elif divergence == "BEARISH":
        signals.append(-0.9)
        details.append("RSI bearish divergence detected — reversal likely")

    avg_signal = round(np.mean(signals), 2) if signals else 0

    return {
        "signal": avg_signal,
        "rsi": round(rsi, 1) if not pd.isna(rsi) else 0,
        "rsi_zone": rsi_zone,
        "macd_cross": int(macd_cross),
        "macd_hist": round(macd_hist, 4) if not pd.isna(macd_hist) else 0,
        "stoch_k": round(stoch_k, 1) if not pd.isna(stoch_k) else 0,
        "divergence": divergence,
        "detail": " | ".join(details),
    }


# ──────────────────────────────────────────────
# Quick test
# ──────────────────────────────────────────────
if __name__ == "__main__":
    from data.fetcher import fetch_single
    from indicators.trend import add_moving_averages

    print("=" * 50)
    print("SwingEdge — Momentum Indicator Test")
    print("=" * 50)

    df = fetch_single("AAPL")
    df = add_moving_averages(df)
    df = add_all_momentum(df)

    latest = df.iloc[-1]
    print(f"\nAAPL Momentum Snapshot:")
    print(f"  RSI:           {latest['RSI']:.1f} ({latest['RSI_Zone']})")
    print(f"  MACD:          {latest['MACD']:.3f}")
    print(f"  MACD Signal:   {latest['MACD_Signal']:.3f}")
    print(f"  MACD Hist:     {latest['MACD_Hist']:.3f}")
    print(f"  Stoch %K:      {latest['Stoch_K']:.1f}")
    print(f"  Stoch %D:      {latest['Stoch_D']:.1f}")
    print(f"  Divergence:    {latest['RSI_Divergence']}")

    signal = get_momentum_signal(df)
    print(f"\n  Momentum Signal:")
    for k, v in signal.items():
        print(f"    {k}: {v}")