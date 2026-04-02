"""
SwingEdge — Candlestick Pattern Recognition
Detects key reversal and continuation patterns.
"""

import pandas as pd
import numpy as np


def detect_all_patterns(df: pd.DataFrame) -> pd.DataFrame:
    """Detect all candlestick patterns and add columns."""
    df = df.copy()
    df["Pattern"] = "NONE"
    df["Pattern_Signal"] = 0  # -1 bearish, 0 neutral, +1 bullish

    if len(df) < 3:
        return df

    o = df["Open"].values
    h = df["High"].values
    l = df["Low"].values
    c = df["Close"].values

    body = np.abs(c - o)
    full_range = h - l
    upper_wick = h - np.maximum(o, c)
    lower_wick = np.minimum(o, c) - l
    avg_body = pd.Series(body).rolling(20).mean().values
    is_green = c > o

    for i in range(2, len(df)):
        atr_approx = np.mean(full_range[max(0, i-14):i]) if i >= 14 else np.mean(full_range[:i+1])
        if atr_approx == 0:
            continue

        pattern = "NONE"
        signal = 0

        # ── HAMMER (bullish reversal) ──
        # Small body at top, long lower wick (2x+ body), little upper wick
        if (lower_wick[i] >= body[i] * 2 and
            upper_wick[i] <= body[i] * 0.5 and
            body[i] > 0 and
            c[i-1] < o[i-1]):  # Prior candle was red
            pattern = "HAMMER"
            signal = 1

        # ── INVERTED HAMMER (bullish reversal after downtrend) ──
        elif (upper_wick[i] >= body[i] * 2 and
              lower_wick[i] <= body[i] * 0.5 and
              body[i] > 0 and
              c[i-1] < o[i-1]):
            pattern = "INV_HAMMER"
            signal = 1

        # ── BULLISH ENGULFING ──
        elif (not is_green[i-1] and is_green[i] and
              o[i] <= c[i-1] and c[i] >= o[i-1] and
              body[i] > body[i-1] * 1.2):
            pattern = "BULL_ENGULFING"
            signal = 1

        # ── BEARISH ENGULFING ──
        elif (is_green[i-1] and not is_green[i] and
              o[i] >= c[i-1] and c[i] <= o[i-1] and
              body[i] > body[i-1] * 1.2):
            pattern = "BEAR_ENGULFING"
            signal = -1

        # ── MORNING STAR (3-candle bullish reversal) ──
        elif (i >= 2 and
              not is_green[i-2] and body[i-2] > avg_body[i-2] * 0.8 and  # Big red
              body[i-1] < avg_body[i-1] * 0.4 and  # Small body (star)
              is_green[i] and body[i] > avg_body[i] * 0.8 and  # Big green
              c[i] > (o[i-2] + c[i-2]) / 2):  # Closes above midpoint of first candle
            pattern = "MORNING_STAR"
            signal = 1

        # ── EVENING STAR (3-candle bearish reversal) ──
        elif (i >= 2 and
              is_green[i-2] and body[i-2] > avg_body[i-2] * 0.8 and
              body[i-1] < avg_body[i-1] * 0.4 and
              not is_green[i] and body[i] > avg_body[i] * 0.8 and
              c[i] < (o[i-2] + c[i-2]) / 2):
            pattern = "EVENING_STAR"
            signal = -1

        # ── DOJI (indecision) ──
        elif body[i] < atr_approx * 0.05 and full_range[i] > atr_approx * 0.5:
            # Dragonfly doji (bullish)
            if lower_wick[i] > upper_wick[i] * 3:
                pattern = "DRAGONFLY_DOJI"
                signal = 1
            # Gravestone doji (bearish)
            elif upper_wick[i] > lower_wick[i] * 3:
                pattern = "GRAVESTONE_DOJI"
                signal = -1
            else:
                pattern = "DOJI"
                signal = 0

        # ── THREE WHITE SOLDIERS (strong bullish) ──
        elif (i >= 2 and
              is_green[i] and is_green[i-1] and is_green[i-2] and
              c[i] > c[i-1] > c[i-2] and
              body[i] > avg_body[i] * 0.6 and
              body[i-1] > avg_body[i-1] * 0.6 and
              body[i-2] > avg_body[i-2] * 0.6):
            pattern = "THREE_WHITE_SOLDIERS"
            signal = 1

        # ── THREE BLACK CROWS (strong bearish) ──
        elif (i >= 2 and
              not is_green[i] and not is_green[i-1] and not is_green[i-2] and
              c[i] < c[i-1] < c[i-2] and
              body[i] > avg_body[i] * 0.6 and
              body[i-1] > avg_body[i-1] * 0.6 and
              body[i-2] > avg_body[i-2] * 0.6):
            pattern = "THREE_BLACK_CROWS"
            signal = -1

        # ── PIERCING LINE (bullish) ──
        elif (not is_green[i-1] and is_green[i] and
              o[i] < l[i-1] and
              c[i] > (o[i-1] + c[i-1]) / 2 and
              c[i] < o[i-1]):
            pattern = "PIERCING_LINE"
            signal = 1

        # ── DARK CLOUD COVER (bearish) ──
        elif (is_green[i-1] and not is_green[i] and
              o[i] > h[i-1] and
              c[i] < (o[i-1] + c[i-1]) / 2 and
              c[i] > o[i-1]):
            pattern = "DARK_CLOUD"
            signal = -1

        if pattern != "NONE":
            df.iloc[i, df.columns.get_loc("Pattern")] = pattern
            df.iloc[i, df.columns.get_loc("Pattern_Signal")] = signal

    return df


def get_pattern_signal(df: pd.DataFrame) -> dict:
    """Get the current candlestick pattern signal."""
    if df.empty:
        return {"signal": 0, "pattern": "NONE", "detail": "No data"}

    # Check last 3 candles for patterns
    recent = df.tail(3)
    patterns_found = recent[recent["Pattern"] != "NONE"]

    if patterns_found.empty:
        return {
            "signal": 0,
            "pattern": "NONE",
            "detail": "No significant candlestick pattern detected",
        }

    latest_pattern = patterns_found.iloc[-1]
    pattern = latest_pattern["Pattern"]
    signal = float(latest_pattern["Pattern_Signal"])

    descriptions = {
        "HAMMER": "Hammer pattern — bullish reversal signal. Buyers pushed price back up after sellers drove it down.",
        "INV_HAMMER": "Inverted hammer — potential bullish reversal. Buyers testing higher prices.",
        "BULL_ENGULFING": "Bullish engulfing — strong reversal signal. Buyers completely overwhelmed sellers.",
        "BEAR_ENGULFING": "Bearish engulfing — strong reversal signal. Sellers completely overwhelmed buyers.",
        "MORNING_STAR": "Morning star — powerful 3-candle bullish reversal. One of the most reliable bottom patterns.",
        "EVENING_STAR": "Evening star — powerful 3-candle bearish reversal. One of the most reliable top patterns.",
        "DRAGONFLY_DOJI": "Dragonfly doji — bullish signal. Strong rejection of lower prices.",
        "GRAVESTONE_DOJI": "Gravestone doji — bearish signal. Strong rejection of higher prices.",
        "DOJI": "Doji — indecision. Market is at a potential turning point.",
        "THREE_WHITE_SOLDIERS": "Three white soldiers — very strong bullish continuation. Sustained buying pressure.",
        "THREE_BLACK_CROWS": "Three black crows — very strong bearish continuation. Sustained selling pressure.",
        "PIERCING_LINE": "Piercing line — bullish reversal. Buyers pushed price above midpoint of prior red candle.",
        "DARK_CLOUD": "Dark cloud cover — bearish reversal. Sellers pushed price below midpoint of prior green candle.",
    }

    detail = descriptions.get(pattern, f"Pattern: {pattern}")

    return {
        "signal": signal,
        "pattern": pattern,
        "detail": detail,
    }


if __name__ == "__main__":
    import sys, os
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from data.fetcher import fetch_single

    print("=" * 60)
    print("  SwingEdge — Candlestick Pattern Test")
    print("=" * 60)

    for ticker in ["AAPL", "NVDA", "JNJ", "BHP.AX"]:
        df = fetch_single(ticker, period="3mo")
        df = detect_all_patterns(df)

        patterns = df[df["Pattern"] != "NONE"]
        print(f"\n  {ticker}: {len(patterns)} patterns found")
        for _, row in patterns.tail(5).iterrows():
            emoji = "🟢" if row["Pattern_Signal"] > 0 else "🔴" if row["Pattern_Signal"] < 0 else "⚪"
            print(f"    {emoji} {str(row.name)[:10]}: {row['Pattern']}")

        sig = get_pattern_signal(df)
        print(f"    Current: {sig['pattern']} ({sig['signal']:+.0f})")
        print(f"    {sig['detail']}")