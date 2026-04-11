"""
SwingEdge — Confluence Scoring Engine
Combines all indicators into a single weighted score per stock.
"""

import pandas as pd
import numpy as np
import sys, os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config.settings import SIGNAL_WEIGHTS, MIN_CONFLUENCE_SCORE

from indicators.trend import add_moving_averages, detect_trend, get_trend_signal
from indicators.momentum import add_all_momentum, get_momentum_signal
from indicators.volatility import add_all_volatility, get_volatility_signal
from indicators.volume import add_all_volume, get_volume_signal
from indicators.levels import get_levels_signal


def apply_all_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Run every indicator on the dataframe."""
    df = add_moving_averages(df)
    df = detect_trend(df)
    df = add_all_momentum(df)
    df = add_all_volatility(df)
    df = add_all_volume(df)

    # Candlestick patterns
    try:
        from indicators.candlestick import detect_all_patterns
        df = detect_all_patterns(df)
    except Exception as e:
        print(f"  [WARN] Candlestick patterns failed: {e}")
        df["Pattern"] = "NONE"
        df["Pattern_Signal"] = 0

    return df


def score_setup(df: pd.DataFrame) -> dict:
    """
    Score a single stock's swing trade setup using weighted confluence.
    
    Each indicator category produces a signal from -1.0 to +1.0.
    Signals are weighted and combined into a final confluence score.
    
    Returns:
        Dict with individual signals, weighted score, and overall verdict.
    """
    if df.empty or len(df) < 50:
        return {
            "score": 0,
            "verdict": "INSUFFICIENT_DATA",
            "signals": {},
            "detail": "Not enough data to analyze",
        }

    # Get current trend for context
    current_trend = df["Trend"].iloc[-1] if "Trend" in df.columns else "SIDEWAYS"

    # ── Collect all signals ──
    trend_sig = get_trend_signal(df)
    momentum_sig = get_momentum_signal(df)
    volatility_sig = get_volatility_signal(df)
    volume_sig = get_volume_signal(df)
    levels_sig = get_levels_signal(df, trend=current_trend)

    # Candlestick pattern signal
    try:
        from indicators.candlestick import get_pattern_signal
        pattern_sig = get_pattern_signal(df)
    except:
        pattern_sig = {"signal": 0, "pattern": "NONE", "detail": ""}

    # Higher Lows detection — THE #1 EDGE SIGNAL
    higher_lows_signal = 0
    higher_lows_detail = ""
    try:
        if len(df) >= 10:
            recent_lows = df["Low"].rolling(5).min()
            if len(recent_lows.dropna()) >= 2:
                current_low = recent_lows.iloc[-1]
                prev_low = recent_lows.iloc[-6] if len(recent_lows) > 6 else recent_lows.iloc[-2]
                if not pd.isna(current_low) and not pd.isna(prev_low):
                    if current_low > prev_low:
                        higher_lows_signal = 1.0
                        higher_lows_detail = "Higher lows pattern — accumulation confirmed. This is the #1 edge signal from backtest optimization."
                    elif current_low < prev_low:
                        higher_lows_signal = -0.5
                        higher_lows_detail = "Lower lows — distribution pattern. Caution."
    except:
        pass

    # ── Map signals to weight keys ──
    raw_signals = {
        "trend_alignment": trend_sig["signal"],
        "rsi_signal": _extract_rsi_signal(momentum_sig),
        "macd_signal": _extract_macd_signal(momentum_sig),
        "bollinger_signal": volatility_sig["signal"],
        "volume_confirmation": volume_sig["signal"],
        "support_resistance": levels_sig["signal"],
        "fib_confluence": _extract_fib_signal(levels_sig),
        "candlestick_pattern": pattern_sig["signal"],
        "higher_lows": higher_lows_signal,
    }

    # ── Apply adaptive weights ──
    weighted_score = 0
    max_possible = 0
    bullish_count = 0
    bearish_count = 0
    weights_used = SIGNAL_WEIGHTS
    adaptive_thresholds = {}

    try:
        from signals.adaptive import score_with_adaptive_weights
        adaptive_result = score_with_adaptive_weights(raw_signals, df)
        normalised_score = adaptive_result["score"]
        bullish_count = adaptive_result["bullish_count"]
        bearish_count = adaptive_result["bearish_count"]
        weights_used = adaptive_result["weights_used"]
        adaptive_thresholds = adaptive_result["thresholds"]
        weighted_score = normalised_score  # Keep in sync
    except Exception as ae:
        # Fallback to static weights
        for key, raw_signal in raw_signals.items():
            weight = SIGNAL_WEIGHTS.get(key, 1.0)
            weighted_score += raw_signal * weight
            max_possible += abs(weight)
            if raw_signal > 0.3:
                bullish_count += 1
            elif raw_signal < -0.3:
                bearish_count += 1

        if max_possible > 0:
            normalised_score = round((weighted_score / max_possible) * 100, 1)
        else:
            normalised_score = 0

    # ── Determine verdict ──
    verdict = _determine_verdict(normalised_score, bullish_count, bearish_count)

    # ── Compile details ──
    all_details = []
    for name, sig in [("Trend", trend_sig), ("Momentum", momentum_sig),
                       ("Volatility", volatility_sig), ("Volume", volume_sig),
                       ("Levels", levels_sig), ("Pattern", pattern_sig)]:
        if sig.get("detail"):
            all_details.append(f"[{name}] {sig['detail']}")

    if higher_lows_detail:
        all_details.append(f"[Accumulation] {higher_lows_detail}")

    return {
        "score": normalised_score,
        "verdict": verdict,
        "bullish_signals": bullish_count,
        "bearish_signals": bearish_count,
        "total_signals": len(raw_signals),
        "raw_signals": raw_signals,
        "weighted_score": round(weighted_score, 2),
        "trend": current_trend,
        "indicators": {
            "trend": trend_sig,
            "momentum": momentum_sig,
            "volatility": volatility_sig,
            "volume": volume_sig,
            "levels": levels_sig,
        },
        "details": all_details,
    }


def _extract_rsi_signal(momentum_sig: dict) -> float:
    """Extract RSI-specific signal from momentum data."""
    rsi = momentum_sig.get("rsi", 50)
    zone = momentum_sig.get("rsi_zone", "NEUTRAL")
    divergence = momentum_sig.get("divergence", "NONE")

    if divergence == "BULLISH":
        return 0.9
    elif divergence == "BEARISH":
        return -0.9
    elif zone == "OVERSOLD":
        return 0.7
    elif zone == "OVERBOUGHT":
        return -0.7
    elif rsi < 45:
        return 0.3  # Approaching oversold
    elif rsi > 55:
        return -0.3
    return 0.0


def _extract_macd_signal(momentum_sig: dict) -> float:
    """Extract MACD-specific signal from momentum data."""
    cross = momentum_sig.get("macd_cross", 0)
    hist = momentum_sig.get("macd_hist", 0)

    if cross == 1:
        return 1.0
    elif cross == -1:
        return -1.0
    elif hist > 0:
        return 0.4
    elif hist < 0:
        return -0.4
    return 0.0


def _extract_fib_signal(levels_sig: dict) -> float:
    """Extract Fibonacci confluence signal."""
    detail = levels_sig.get("detail", "")
    if "Fib" in detail and "retracement" in detail:
        return 0.8
    return 0.0


def _determine_verdict(score: float, bullish: int, bearish: int) -> str:
    """
    Map score to a human-readable verdict.
    
    Score ranges:
      70+    STRONG_BUY
      40-70  BUY
      10-40  LEAN_BULLISH
     -10-10  NEUTRAL
     -40--10 LEAN_BEARISH
     -70--40 SELL
     -70-    STRONG_SELL
    """
    if score >= 70:
        return "STRONG_BUY"
    elif score >= 40:
        return "BUY"
    elif score >= 10:
        return "LEAN_BULLISH"
    elif score >= -10:
        return "NEUTRAL"
    elif score >= -40:
        return "LEAN_BEARISH"
    elif score >= -70:
        return "SELL"
    else:
        return "STRONG_SELL"


# ──────────────────────────────────────────────
# Quick test
# ──────────────────────────────────────────────
if __name__ == "__main__":
    from data.fetcher import fetch_single

    print("=" * 60)
    print("  SwingEdge — Confluence Scoring Engine Test")
    print("=" * 60)

    tickers = ["AAPL", "NVDA", "MSFT", "BHP.AX"]

    for ticker in tickers:
        print(f"\n{'─' * 60}")
        print(f"  Analyzing {ticker}...")
        print(f"{'─' * 60}")

        df = fetch_single(ticker)
        if df.empty:
            print(f"  No data for {ticker}")
            continue

        df = apply_all_indicators(df)
        result = score_setup(df)

        print(f"\n  Trend:           {result['trend']}")
        print(f"  Confluence Score: {result['score']}")
        print(f"  Verdict:         {result['verdict']}")
        print(f"  Bullish Signals:  {result['bullish_signals']}/{result['total_signals']}")
        print(f"  Bearish Signals:  {result['bearish_signals']}/{result['total_signals']}")

        print(f"\n  Raw Signals:")
        for name, val in result["raw_signals"].items():
            bar = "█" * int(abs(val) * 10)
            direction = "+" if val > 0 else "-" if val < 0 else " "
            print(f"    {name:25s} {direction}{bar:10s} ({val:+.2f})")

        print(f"\n  Analysis:")
        for detail in result["details"]:
            print(f"    {detail}")