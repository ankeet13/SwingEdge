"""
SwingEdge — Adaptive Signal Weighting
Adjusts confluence weights based on market regime and volatility.
Static weights are for amateurs. Adaptive weights are the edge.
"""

import pandas as pd
import numpy as np
import sys, os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


# Weight profiles for different market conditions
WEIGHT_PROFILES = {
    "BULL": {
        # In bull markets: trend and momentum matter most
        "trend_alignment": 2.0,
        "rsi_signal": 0.8,       # RSI oversold = great buy in bulls
        "macd_signal": 1.3,
        "bollinger_signal": 0.8,
        "volume_confirmation": 1.0,
        "support_resistance": 1.2,
        "fib_confluence": 1.0,
        "candlestick_pattern": 0.9,
    },
    "BEAR": {
        # In bear markets: be very selective, volume and levels matter more
        "trend_alignment": 1.0,   # Don't fight the trend as hard
        "rsi_signal": 1.5,        # RSI oversold bounces are key in bears
        "macd_signal": 1.5,       # Need strong momentum confirmation
        "bollinger_signal": 1.3,   # Mean reversion works in bears
        "volume_confirmation": 1.5, # Volume confirmation critical
        "support_resistance": 1.8, # Support levels are lifelines
        "fib_confluence": 1.2,
        "candlestick_pattern": 1.3, # Reversal patterns matter more
    },
    "RANGE": {
        # In ranging markets: mean reversion and levels dominate
        "trend_alignment": 0.5,   # Trend is useless in ranges
        "rsi_signal": 1.5,        # RSI extremes = mean reversion
        "macd_signal": 0.8,
        "bollinger_signal": 1.8,   # Bollinger bands = the range
        "volume_confirmation": 1.0,
        "support_resistance": 2.0, # S/R levels define the range
        "fib_confluence": 1.3,
        "candlestick_pattern": 1.2,
    },
    "HIGH_VOL": {
        # High volatility overlay — widen criteria, need stronger signals
        "trend_alignment": 1.5,
        "rsi_signal": 1.3,
        "macd_signal": 1.0,
        "bollinger_signal": 0.6,   # Bollinger bands too wide to be useful
        "volume_confirmation": 1.5,
        "support_resistance": 1.5,
        "fib_confluence": 0.8,
        "candlestick_pattern": 1.0,
    },
    "LOW_VOL": {
        # Low volatility — squeeze setups and breakouts
        "trend_alignment": 1.0,
        "rsi_signal": 0.8,
        "macd_signal": 1.0,
        "bollinger_signal": 2.0,   # Squeeze detection is key
        "volume_confirmation": 1.5, # Volume breakout confirmation
        "support_resistance": 1.0,
        "fib_confluence": 1.0,
        "candlestick_pattern": 1.0,
    },
}

# Default (fallback)
DEFAULT_WEIGHTS = {
    "trend_alignment": 1.5,
    "rsi_signal": 1.0,
    "macd_signal": 1.0,
    "bollinger_signal": 1.0,
    "volume_confirmation": 1.2,
    "support_resistance": 1.3,
    "fib_confluence": 1.0,
    "candlestick_pattern": 1.1,
}


def get_adaptive_weights(df: pd.DataFrame) -> dict:
    """
    Determine the best weight profile based on current market conditions.
    Blends regime-based and volatility-based profiles.
    """
    regime = str(df["Regime"].iloc[-1]) if "Regime" in df.columns else "UNKNOWN"
    atr_pct = float(df["ATR_Pct"].iloc[-1]) if "ATR_Pct" in df.columns else 2.0

    # Get regime profile
    if regime in WEIGHT_PROFILES:
        regime_weights = WEIGHT_PROFILES[regime]
    else:
        regime_weights = DEFAULT_WEIGHTS

    # Determine volatility overlay
    if atr_pct > 4.0:
        vol_weights = WEIGHT_PROFILES["HIGH_VOL"]
        vol_blend = 0.3  # 30% volatility influence
    elif atr_pct < 1.5:
        vol_weights = WEIGHT_PROFILES["LOW_VOL"]
        vol_blend = 0.3
    else:
        vol_weights = DEFAULT_WEIGHTS
        vol_blend = 0.0

    # Blend regime + volatility
    final_weights = {}
    for key in DEFAULT_WEIGHTS:
        regime_val = regime_weights.get(key, DEFAULT_WEIGHTS[key])
        vol_val = vol_weights.get(key, DEFAULT_WEIGHTS[key])
        final_weights[key] = round(regime_val * (1 - vol_blend) + vol_val * vol_blend, 2)

    return final_weights


def get_adaptive_thresholds(df: pd.DataFrame) -> dict:
    """
    Adjust signal thresholds based on market conditions.
    In bear markets, require stronger signals. In bull markets, be more aggressive.
    """
    regime = str(df["Regime"].iloc[-1]) if "Regime" in df.columns else "UNKNOWN"
    atr_pct = float(df["ATR_Pct"].iloc[-1]) if "ATR_Pct" in df.columns else 2.0

    if regime == "BULL":
        return {
            "min_confluence_score": 15,    # Lower bar in bulls
            "rsi_oversold": 38,            # Don't need as deep oversold
            "rsi_overbought": 72,          # Higher ceiling
            "min_rr_ratio": 2.0,           # Accept slightly lower R:R
            "min_bullish_signals": 3,      # Fewer signals needed
            "confidence_label": "Bull market — lower bar for entry, but still manage risk.",
        }
    elif regime == "BEAR":
        return {
            "min_confluence_score": 25,    # Higher bar but still achievable
            "rsi_oversold": 30,            # Need oversold
            "rsi_overbought": 62,          # Lower ceiling
            "min_rr_ratio": 2.5,           # Demand better R:R
            "min_bullish_signals": 4,      # Need more signals agreeing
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
    """
    Score a setup using adaptive weights instead of static ones.
    
    Returns:
        Dict with weighted score, regime info, and weight profile used.
    """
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

    # Normalise to -100 to +100
    if max_possible > 0:
        normalised = round((weighted_score / max_possible) * 100, 1)
    else:
        normalised = 0

    # Apply threshold checks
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