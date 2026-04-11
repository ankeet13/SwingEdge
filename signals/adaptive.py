"""
SwingEdge — Adaptive Signal Weighting
Adjusts confluence weights based on market regime and volatility.
Static weights are for amateurs. Adaptive weights are the edge.
"""

import pandas as pd
import numpy as np
import sys, os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


WEIGHT_PROFILES = {
    "BULL": {
        "trend_alignment": 2.0,
        "rsi_signal": 0.8,
        "macd_signal": 1.3,
        "bollinger_signal": 0.8,
        "volume_confirmation": 1.0,
        "support_resistance": 1.2,
        "fib_confluence": 1.0,
        "candlestick_pattern": 0.9,
        "higher_lows": 2.0,
    },
    "BEAR": {
        "trend_alignment": 1.0,
        "rsi_signal": 1.5,
        "macd_signal": 1.5,
        "bollinger_signal": 1.3,
        "volume_confirmation": 1.5,
        "support_resistance": 1.8,
        "fib_confluence": 1.2,
        "candlestick_pattern": 1.3,
        "higher_lows": 2.5,      # Even more important in bears
    },
    "RANGE": {
        "trend_alignment": 0.5,
        "rsi_signal": 1.5,
        "macd_signal": 0.8,
        "bollinger_signal": 1.8,
        "volume_confirmation": 1.0,
        "support_resistance": 2.0,
        "fib_confluence": 1.3,
        "candlestick_pattern": 1.2,
        "higher_lows": 2.0,
    },
    "HIGH_VOL": {
        "trend_alignment": 1.5,
        "rsi_signal": 1.3,
        "macd_signal": 1.0,
        "bollinger_signal": 0.6,
        "volume_confirmation": 1.5,
        "support_resistance": 1.5,
        "fib_confluence": 0.8,
        "candlestick_pattern": 1.0,
        "higher_lows": 2.0,
    },
    "LOW_VOL": {
        "trend_alignment": 1.0,
        "rsi_signal": 0.8,
        "macd_signal": 1.0,
        "bollinger_signal": 2.0,
        "volume_confirmation": 1.5,
        "support_resistance": 1.0,
        "fib_confluence": 1.0,
        "candlestick_pattern": 1.0,
        "higher_lows": 2.0,
    },
}

DEFAULT_WEIGHTS = {
    "trend_alignment": 1.5,
    "rsi_signal": 1.2,
    "macd_signal": 0.7,
    "bollinger_signal": 0.8,
    "volume_confirmation": 0.6,
    "support_resistance": 1.5,
    "fib_confluence": 1.0,
    "candlestick_pattern": 1.1,
    "higher_lows": 2.0,
}


def get_adaptive_weights(df: pd.DataFrame) -> dict:
    regime = str(df["Regime"].iloc[-1]) if "Regime" in df.columns else "UNKNOWN"
    atr_pct = float(df["ATR_Pct"].iloc[-1]) if "ATR_Pct" in df.columns else 2.0

    if regime in WEIGHT_PROFILES:
        regime_weights = WEIGHT_PROFILES[regime]
    else:
        regime_weights = DEFAULT_WEIGHTS

    if atr_pct > 4.0:
        vol_weights = WEIGHT_PROFILES["HIGH_VOL"]
        vol_blend = 0.3
    elif atr_pct < 1.5:
        vol_weights = WEIGHT_PROFILES["LOW_VOL"]
        vol_blend = 0.3
    else:
        vol_weights = DEFAULT_WEIGHTS
        vol_blend = 0.0

    final_weights = {}
    for key in DEFAULT_WEIGHTS:
        regime_val = regime_weights.get(key, DEFAULT_WEIGHTS[key])
        vol_val = vol_weights.get(key, DEFAULT_WEIGHTS[key])
        final_weights[key] = round(regime_val * (1 - vol_blend) + vol_val * vol_blend, 2)

    return final_weights


def get_adaptive_thresholds(df: pd.DataFrame) -> dict:
    regime = str(df["Regime"].iloc[-1]) if "Regime" in df.columns else "UNKNOWN"

    if regime == "BULL":
        return {
            "min_confluence_score": 15,
            "rsi_oversold": 38,
            "rsi_overbought": 72,
            "min_rr_ratio": 2.0,
            "min_bullish_signals": 3,
            "confidence_label": "Bull market — lower bar for entry, but still manage risk.",
        }
    elif regime == "BEAR":
        return {
            "min_confluence_score": 25,
            "rsi_oversold": 30,
            "rsi_overbought": 62,
            "min_rr_ratio": 2.5,
            "min_bullish_signals": 4,
            "confidence_label": "Bear market — higher bar for entry. Only the strongest setups.",
        }
    elif regime == "RANGE":
        return {
            "min_confluence_score": 20,
            "rsi_oversold": 30,
            "rsi_overbought": 70,
            "min_rr_ratio": 2.0,
            "min_bullish_signals": 3,
            "confidence_label": "Ranging market — focus on support bounces and mean reversion.",
        }
    else:
        return {
            "min_confluence_score": 20,
            "rsi_oversold": 35,
            "rsi_overbought": 65,
            "min_rr_ratio": 2.5,
            "min_bullish_signals": 4,
            "confidence_label": "Standard thresholds applied.",
        }


def score_with_adaptive_weights(raw_signals: dict, df: pd.DataFrame) -> dict:
    weights = get_adaptive_weights(df)
    thresholds = get_adaptive_thresholds(df)

    weighted_score = 0
    max_possible = 0
    bullish_count = 0
    bearish_count = 0

    for key, raw_signal in raw_signals.items():
        weight = weights.get(key, 1.0)
        weighted_score += raw_signal * weight
        max_possible += abs(weight)

        if raw_signal > 0.3:
            bullish_count += 1
        elif raw_signal < -0.3:
            bearish_count += 1

    if max_possible > 0:
        normalised = round((weighted_score / max_possible) * 100, 1)
    else:
        normalised = 0

    regime = str(df["Regime"].iloc[-1]) if "Regime" in df.columns else "UNKNOWN"
    meets_threshold = (
        normalised >= thresholds["min_confluence_score"] and
        bullish_count >= thresholds["min_bullish_signals"]
    )

    return {
        "score": normalised,
        "meets_threshold": meets_threshold,
        "weights_used": weights,
        "thresholds": thresholds,
        "regime": regime,
        "bullish_count": bullish_count,
        "bearish_count": bearish_count,
    }


if __name__ == "__main__":
    print("=" * 60)
    print("  SwingEdge — Adaptive Weights Test")
    print("=" * 60)

    from data.fetcher import fetch_single
    from signals.confluence import apply_all_indicators

    try:
        from ml.advanced_features import detect_market_regime
    except:
        detect_market_regime = None

    for ticker in ["AAPL", "JNJ", "XOM"]:
        print(f"\n  {ticker}:")
        df = fetch_single(ticker, period="6mo")
        df = apply_all_indicators(df)

        if detect_market_regime:
            df = detect_market_regime(df)

        regime = df["Regime"].iloc[-1] if "Regime" in df.columns else "UNKNOWN"
        atr_pct = df["ATR_Pct"].iloc[-1] if "ATR_Pct" in df.columns else 0

        weights = get_adaptive_weights(df)
        thresholds = get_adaptive_thresholds(df)

        print(f"    Regime: {regime} | ATR%: {atr_pct:.1f}")
        print(f"    Thresholds: min_score={thresholds['min_confluence_score']}, "
              f"min_signals={thresholds['min_bullish_signals']}, "
              f"min_rr={thresholds['min_rr_ratio']}")
        print(f"    {thresholds['confidence_label']}")
        print(f"    Weights:")
        for k, v in weights.items():
            default = DEFAULT_WEIGHTS.get(k, 1.0)
            change = "▲" if v > default else "▼" if v < default else "="
            print(f"      {k:25s} {v:.2f} {change} (default: {default:.2f})")