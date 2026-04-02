"""
SwingEdge — Price Levels
Support/Resistance detection, Fibonacci retracement & extensions.
"""

import pandas as pd
import numpy as np
import sys, os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config.settings import FIB_RETRACEMENT, FIB_EXTENSION


def find_swing_points(df: pd.DataFrame, window: int = 5) -> pd.DataFrame:
    """
    Identify swing highs and swing lows in price data.
    A swing high = a high that is higher than 'window' bars on each side.
    A swing low  = a low that is lower than 'window' bars on each side.
    """
    df = df.copy()
    df["Swing_High"] = np.nan
    df["Swing_Low"] = np.nan

    highs = df["High"].values
    lows = df["Low"].values

    for i in range(window, len(df) - window):
        # Swing high
        if highs[i] == max(highs[i - window:i + window + 1]):
            df.iloc[i, df.columns.get_loc("Swing_High")] = highs[i]

        # Swing low
        if lows[i] == min(lows[i - window:i + window + 1]):
            df.iloc[i, df.columns.get_loc("Swing_Low")] = lows[i]

    return df


def find_support_resistance(df: pd.DataFrame, num_levels: int = 3) -> dict:
    """
    Find key support and resistance levels from swing points.
    Groups nearby swing points into clusters and returns the strongest zones.
    
    Returns:
        Dict with lists of support and resistance price levels.
    """
    if "Swing_High" not in df.columns or "Swing_Low" not in df.columns:
        df = find_swing_points(df)

    current_price = df["Close"].iloc[-1]

    # Collect all swing points
    swing_highs = df["Swing_High"].dropna().values
    swing_lows = df["Swing_Low"].dropna().values

    # Cluster nearby levels (within 1.5% of each other)
    def cluster_levels(levels, threshold_pct=1.5):
        if len(levels) == 0:
            return []
        sorted_levels = sorted(levels)
        clusters = []
        current_cluster = [sorted_levels[0]]

        for level in sorted_levels[1:]:
            if (level - current_cluster[0]) / current_cluster[0] * 100 <= threshold_pct:
                current_cluster.append(level)
            else:
                clusters.append({
                    "price": round(np.mean(current_cluster), 2),
                    "touches": len(current_cluster),
                    "strength": len(current_cluster),
                })
                current_cluster = [level]

        clusters.append({
            "price": round(np.mean(current_cluster), 2),
            "touches": len(current_cluster),
            "strength": len(current_cluster),
        })

        # Sort by strength (most touches = strongest level)
        return sorted(clusters, key=lambda x: x["strength"], reverse=True)

    all_highs = cluster_levels(swing_highs)
    all_lows = cluster_levels(swing_lows)

    # Resistance = clustered levels ABOVE current price
    resistance = [
        lvl for lvl in all_highs if lvl["price"] > current_price
    ][:num_levels]

    # Support = clustered levels BELOW current price
    support = [
        lvl for lvl in all_lows if lvl["price"] < current_price
    ][:num_levels]

    # If not enough levels from swing points, use recent highs/lows
    if len(resistance) < num_levels:
        recent_high = df["High"].rolling(20).max().iloc[-1]
        if recent_high > current_price:
            resistance.append({"price": round(recent_high, 2), "touches": 1, "strength": 1})

    if len(support) < num_levels:
        recent_low = df["Low"].rolling(20).min().iloc[-1]
        if recent_low < current_price:
            support.append({"price": round(recent_low, 2), "touches": 1, "strength": 1})

    return {
        "current_price": round(current_price, 2),
        "resistance": resistance,
        "support": support,
    }


def calculate_fibonacci(df: pd.DataFrame, trend: str = "UP") -> dict:
    """
    Calculate Fibonacci retracement and extension levels.
    
    For uptrend: measures from recent swing low to swing high.
    For downtrend: measures from recent swing high to swing low.
    
    Returns:
        Dict with retracement and extension price levels.
    """
    if "Swing_High" not in df.columns:
        df = find_swing_points(df)

    highs = df["Swing_High"].dropna()
    lows = df["Swing_Low"].dropna()

    if len(highs) == 0 or len(lows) == 0:
        return {"retracement": {}, "extension": {}}

    if trend in ("UP", "STRONG_UP"):
        # Uptrend: swing low → swing high, retracement downward
        swing_low = lows.iloc[-1]
        # Find the highest swing high AFTER the last swing low
        high_after_low = highs[highs.index >= lows.index[-1]]
        if len(high_after_low) > 0:
            swing_high = high_after_low.iloc[-1]
        else:
            swing_high = highs.iloc[-1]

        diff = swing_high - swing_low
        retracement = {
            f"{int(level*100)}%": round(swing_high - (diff * level), 2)
            for level in FIB_RETRACEMENT
        }
        extension = {
            f"{int(level*100)}%": round(swing_low + (diff * level), 2)
            for level in FIB_EXTENSION
        }

    else:
        # Downtrend: swing high → swing low, retracement upward
        swing_high = highs.iloc[-1]
        low_after_high = lows[lows.index >= highs.index[-1]]
        if len(low_after_high) > 0:
            swing_low = low_after_high.iloc[-1]
        else:
            swing_low = lows.iloc[-1]

        diff = swing_high - swing_low
        retracement = {
            f"{int(level*100)}%": round(swing_low + (diff * level), 2)
            for level in FIB_RETRACEMENT
        }
        extension = {
            f"{int(level*100)}%": round(swing_high - (diff * level), 2)
            for level in FIB_EXTENSION
        }

    return {
        "swing_high": round(swing_high, 2) if not pd.isna(swing_high) else 0,
        "swing_low": round(swing_low, 2) if not pd.isna(swing_low) else 0,
        "retracement": retracement,
        "extension": extension,
    }


def get_levels_signal(df: pd.DataFrame, trend: str = "SIDEWAYS") -> dict:
    """
    Evaluate how close price is to key support/resistance and Fibonacci levels.
    
    Returns:
        Dict with proximity signals and score from -1.0 to +1.0
    """
    if df.empty:
        return {"signal": 0, "detail": "No data"}

    df = find_swing_points(df)
    sr = find_support_resistance(df)
    fib = calculate_fibonacci(df, trend=trend)
    current = sr["current_price"]

    signals = []
    details = []

    # ── Support Proximity ──
    if sr["support"]:
        nearest_support = sr["support"][0]["price"]
        dist_to_support = ((current - nearest_support) / current) * 100

        if dist_to_support <= 1.5:
            signals.append(0.8)
            details.append(f"Price near support ${nearest_support} ({dist_to_support:.1f}% away)")
        elif dist_to_support <= 3.0:
            signals.append(0.4)
            details.append(f"Support at ${nearest_support} ({dist_to_support:.1f}% below)")
        else:
            signals.append(0.0)
            details.append(f"Nearest support: ${nearest_support} ({dist_to_support:.1f}% below)")

    # ── Resistance Proximity ──
    if sr["resistance"]:
        nearest_resistance = sr["resistance"][0]["price"]
        dist_to_resistance = ((nearest_resistance - current) / current) * 100

        if dist_to_resistance <= 1.5:
            signals.append(-0.5)
            details.append(f"Price near resistance ${nearest_resistance} — potential ceiling")
        else:
            details.append(f"Nearest resistance: ${nearest_resistance} ({dist_to_resistance:.1f}% above)")

    # ── Fibonacci Confluence ──
    if fib["retracement"]:
        for level_name, level_price in fib["retracement"].items():
            dist = abs((current - level_price) / current) * 100
            if dist <= 1.0:
                signals.append(0.7)
                details.append(f"Price at Fib {level_name} retracement (${level_price})")
                break  # Only count the strongest fib confluence

    avg_signal = round(np.mean(signals), 2) if signals else 0

    return {
        "signal": avg_signal,
        "support_levels": sr["support"],
        "resistance_levels": sr["resistance"],
        "fib_retracement": fib.get("retracement", {}),
        "fib_extension": fib.get("extension", {}),
        "swing_high": fib.get("swing_high", 0),
        "swing_low": fib.get("swing_low", 0),
        "detail": " | ".join(details),
    }


# ──────────────────────────────────────────────
# Quick test
# ──────────────────────────────────────────────
if __name__ == "__main__":
    from data.fetcher import fetch_single
    from indicators.trend import add_moving_averages, detect_trend

    print("=" * 50)
    print("SwingEdge — Levels Indicator Test")
    print("=" * 50)

    df = fetch_single("AAPL")
    df = add_moving_averages(df)
    df = detect_trend(df)

    current_trend = df["Trend"].iloc[-1]
    print(f"\nAAPL current trend: {current_trend}")

    df = find_swing_points(df)
    sr = find_support_resistance(df)

    print(f"\nSupport Levels:")
    for lvl in sr["support"]:
        print(f"  ${lvl['price']} (strength: {lvl['strength']})")

    print(f"\nResistance Levels:")
    for lvl in sr["resistance"]:
        print(f"  ${lvl['price']} (strength: {lvl['strength']})")

    fib = calculate_fibonacci(df, trend=current_trend)
    print(f"\nFibonacci (Swing: ${fib['swing_low']} → ${fib['swing_high']}):")
    print(f"  Retracement:")
    for name, price in fib["retracement"].items():
        print(f"    {name}: ${price}")
    print(f"  Extension:")
    for name, price in fib["extension"].items():
        print(f"    {name}: ${price}")

    signal = get_levels_signal(df, trend=current_trend)
    print(f"\n  Levels Signal:")
    print(f"    signal: {signal['signal']}")
    print(f"    detail: {signal['detail']}")