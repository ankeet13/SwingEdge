"""
SwingEdge — Advanced ML Features
Multi-timeframe, market regime, relative strength, and enhanced patterns.
"""

import pandas as pd
import numpy as np
import sys, os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from data.fetcher import fetch_single
from signals.confluence import apply_all_indicators


def add_multi_timeframe(df_daily: pd.DataFrame, ticker: str) -> pd.DataFrame:
    """
    Add weekly timeframe alignment signals.
    The best setups have daily AND weekly trends aligned.
    """
    df = df_daily.copy()

    # Fetch weekly data
    try:
        df_weekly = fetch_single(ticker, period="2y", interval="1wk")
        if df_weekly.empty or len(df_weekly) < 30:
            df["Weekly_Trend"] = 0
            df["MTF_Aligned"] = 0
            return df

        # Weekly EMAs
        df_weekly["W_EMA20"] = df_weekly["Close"].ewm(span=20, adjust=False).mean()
        df_weekly["W_EMA50"] = df_weekly["Close"].ewm(span=50, adjust=False).mean()

        # Weekly RSI
        delta = df_weekly["Close"].diff()
        gain = delta.where(delta > 0, 0.0)
        loss = -delta.where(delta < 0, 0.0)
        avg_gain = gain.ewm(alpha=1/14, min_periods=14, adjust=False).mean()
        avg_loss = loss.ewm(alpha=1/14, min_periods=14, adjust=False).mean()
        rs = avg_gain / avg_loss
        df_weekly["W_RSI"] = 100 - (100 / (1 + rs))

        # Weekly trend score
        df_weekly["W_Trend"] = np.where(
            (df_weekly["Close"] > df_weekly["W_EMA20"]) & (df_weekly["W_EMA20"] > df_weekly["W_EMA50"]), 2,
            np.where(df_weekly["Close"] > df_weekly["W_EMA50"], 1,
            np.where((df_weekly["Close"] < df_weekly["W_EMA20"]) & (df_weekly["W_EMA20"] < df_weekly["W_EMA50"]), -2,
            np.where(df_weekly["Close"] < df_weekly["W_EMA50"], -1, 0)))
        )

        # Map weekly data to daily
        df_weekly_mapped = df_weekly[["W_Trend", "W_RSI"]].copy()
        df_weekly_mapped.index = pd.to_datetime(df_weekly_mapped.index).tz_localize(None)
        df.index = pd.to_datetime(df.index).tz_localize(None)

        df["Weekly_Trend"] = 0
        df["Weekly_RSI"] = 50.0

        for i in range(len(df)):
            date = df.index[i]
            mask = df_weekly_mapped.index <= date
            if mask.any():
                latest_weekly = df_weekly_mapped[mask].iloc[-1]
                df.iloc[i, df.columns.get_loc("Weekly_Trend")] = latest_weekly["W_Trend"]
                df.iloc[i, df.columns.get_loc("Weekly_RSI")] = latest_weekly["W_RSI"]

        # Multi-timeframe alignment
        daily_trend = df["Trend_Score"] if "Trend_Score" in df.columns else 0
        df["MTF_Aligned"] = np.where(
            (daily_trend > 0) & (df["Weekly_Trend"] > 0), 1,
            np.where((daily_trend < 0) & (df["Weekly_Trend"] < 0), -1, 0)
        )

    except Exception as e:
        print(f"  [WARN] Weekly data failed for {ticker}: {e}")
        df["Weekly_Trend"] = 0
        df["Weekly_RSI"] = 50.0
        df["MTF_Aligned"] = 0

    return df


def detect_market_regime(df: pd.DataFrame) -> pd.DataFrame:
    """
    Detect whether we're in a bull, bear, or ranging market.
    Uses long-term trend + volatility regime.
    
    BULL:   Price > EMA200 + EMA200 rising + low/moderate volatility
    BEAR:   Price < EMA200 + EMA200 falling
    RANGE:  Choppy, no clear direction, BB squeeze
    """
    df = df.copy()

    if "EMA_200" not in df.columns or "ATR_Pct" not in df.columns:
        df["Regime"] = "UNKNOWN"
        df["Regime_Score"] = 0
        return df

    # EMA200 slope (20-day lookback)
    df["EMA200_Slope"] = df["EMA_200"].pct_change(20) * 100

    # Volatility regime
    atr_median = df["ATR_Pct"].rolling(60).median()
    df["Vol_Regime"] = np.where(df["ATR_Pct"] > atr_median * 1.3, "HIGH",
                       np.where(df["ATR_Pct"] < atr_median * 0.7, "LOW", "NORMAL"))

    # ADX-like trend strength (using directional movement)
    plus_dm = df["High"].diff()
    minus_dm = -df["Low"].diff()
    plus_dm = plus_dm.where((plus_dm > minus_dm) & (plus_dm > 0), 0)
    minus_dm = minus_dm.where((minus_dm > plus_dm) & (minus_dm > 0), 0)

    atr_smooth = df["ATR"] if "ATR" in df.columns else (df["High"] - df["Low"]).rolling(14).mean()
    plus_di = 100 * (plus_dm.ewm(span=14, adjust=False).mean() / atr_smooth)
    minus_di = 100 * (minus_dm.ewm(span=14, adjust=False).mean() / atr_smooth)
    dx = (abs(plus_di - minus_di) / (plus_di + minus_di + 0.001)) * 100
    df["ADX"] = dx.ewm(span=14, adjust=False).mean()

    # Regime classification
    conditions_bull = (
        (df["Close"] > df["EMA_200"]) &
        (df["EMA200_Slope"] > 0) &
        (df["ADX"] > 20)
    )
    conditions_bear = (
        (df["Close"] < df["EMA_200"]) &
        (df["EMA200_Slope"] < 0) &
        (df["ADX"] > 20)
    )
    conditions_range = df["ADX"] <= 20

    df["Regime"] = np.select(
        [conditions_bull, conditions_bear, conditions_range],
        ["BULL", "BEAR", "RANGE"],
        default="TRANSITION"
    )

    df["Regime_Score"] = np.select(
        [conditions_bull, conditions_bear, conditions_range],
        [1.0, -1.0, 0.0],
        default=0.0
    )

    return df


def calculate_relative_strength(ticker: str, benchmark: str = "SPY",
                                  period: str = "6mo") -> dict:
    """
    Calculate relative strength vs benchmark (SPY).
    Stocks outperforming SPY in an uptrend are the strongest setups.
    """
    try:
        df_stock = fetch_single(ticker, period=period)
        df_bench = fetch_single(benchmark, period=period)

        if df_stock.empty or df_bench.empty:
            return {"rs_score": 0, "rs_rank": "NEUTRAL", "detail": "No data"}

        # Align dates
        common = df_stock.index.intersection(df_bench.index)
        if len(common) < 20:
            return {"rs_score": 0, "rs_rank": "NEUTRAL", "detail": "Insufficient overlap"}

        stock_rets = df_stock.loc[common, "Close"].pct_change()
        bench_rets = df_bench.loc[common, "Close"].pct_change()

        # Relative strength over multiple periods
        periods = {"1m": 21, "3m": 63, "6m": 126}
        rs_scores = {}

        for name, days in periods.items():
            if len(common) >= days:
                s_ret = (df_stock.loc[common, "Close"].iloc[-1] / df_stock.loc[common, "Close"].iloc[-days] - 1) * 100
                b_ret = (df_bench.loc[common, "Close"].iloc[-1] / df_bench.loc[common, "Close"].iloc[-days] - 1) * 100
                rs_scores[name] = round(float(s_ret - b_ret), 2)
            else:
                rs_scores[name] = 0

        # Weighted RS: recent performance matters more
        weights = {"1m": 0.5, "3m": 0.3, "6m": 0.2}
        composite = sum(rs_scores.get(k, 0) * w for k, w in weights.items())

        if composite > 10:
            rank = "STRONG_OUTPERFORM"
        elif composite > 3:
            rank = "OUTPERFORM"
        elif composite > -3:
            rank = "INLINE"
        elif composite > -10:
            rank = "UNDERPERFORM"
        else:
            rank = "STRONG_UNDERPERFORM"

        return {
            "rs_score": round(composite, 2),
            "rs_rank": rank,
            "rs_1m": rs_scores.get("1m", 0),
            "rs_3m": rs_scores.get("3m", 0),
            "rs_6m": rs_scores.get("6m", 0),
            "detail": f"RS vs SPY: {composite:+.1f}% ({rank.replace('_',' ').lower()})",
        }

    except Exception as e:
        return {"rs_score": 0, "rs_rank": "NEUTRAL", "detail": str(e)}


def add_advanced_pattern_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add pattern recognition features for ML."""
    df = df.copy()

    # Consolidation detection (narrow range days)
    df["Range_Pct"] = ((df["High"] - df["Low"]) / df["Close"]) * 100
    df["Consolidating"] = (df["Range_Pct"].rolling(5).mean() < df["Range_Pct"].rolling(20).mean() * 0.6).astype(int)

    # Higher lows detection (accumulation)
    lows_5 = df["Low"].rolling(5).min()
    df["Higher_Lows"] = (lows_5 > lows_5.shift(5)).astype(int)

    # Lower highs detection (distribution)
    highs_5 = df["High"].rolling(5).max()
    df["Lower_Highs"] = (highs_5 < highs_5.shift(5)).astype(int)

    # Gap detection
    df["Gap_Up"] = ((df["Open"] > df["Close"].shift(1) * 1.01)).astype(int)
    df["Gap_Down"] = ((df["Open"] < df["Close"].shift(1) * 0.99)).astype(int)

    # Inside day (today's range within yesterday's)
    df["Inside_Day"] = ((df["High"] < df["High"].shift(1)) & (df["Low"] > df["Low"].shift(1))).astype(int)

    # Consecutive closes above/below EMA
    if "EMA_20" in df.columns:
        above = (df["Close"] > df["EMA_20"]).astype(int)
        df["Days_Above_EMA20"] = above.groupby((above != above.shift()).cumsum()).cumsum() * above
        below = (df["Close"] < df["EMA_20"]).astype(int)
        df["Days_Below_EMA20"] = below.groupby((below != below.shift()).cumsum()).cumsum() * below

    # Price momentum score (rate of change)
    df["ROC_5"] = df["Close"].pct_change(5) * 100
    df["ROC_10"] = df["Close"].pct_change(10) * 100
    df["ROC_20"] = df["Close"].pct_change(20) * 100

    return df


def get_enhanced_feature_columns() -> list:
    """Extended feature list including advanced features."""
    from ml.features import get_feature_columns
    base = get_feature_columns()

    advanced = [
        "Weekly_Trend", "Weekly_RSI", "MTF_Aligned",
        "Regime_Score", "ADX",
        "Consolidating", "Higher_Lows", "Lower_Highs",
        "Gap_Up", "Gap_Down", "Inside_Day",
        "Days_Above_EMA20", "Days_Below_EMA20",
        "ROC_5", "ROC_10", "ROC_20",
        "Pattern_Signal",
    ]

    return base + advanced


# ──────────────────────────────────────────────
# Quick test
# ──────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 60)
    print("  SwingEdge — Advanced Features Test")
    print("=" * 60)

    ticker = "AAPL"
    df = fetch_single(ticker, period="1y")
    df = apply_all_indicators(df)

    # Multi-timeframe
    print(f"\n  Multi-Timeframe ({ticker}):")
    df = add_multi_timeframe(df, ticker)
    print(f"    Weekly Trend: {df['Weekly_Trend'].iloc[-1]}")
    print(f"    MTF Aligned:  {df['MTF_Aligned'].iloc[-1]}")

    # Market regime
    print(f"\n  Market Regime:")
    df = detect_market_regime(df)
    print(f"    Regime: {df['Regime'].iloc[-1]}")
    print(f"    ADX:    {df['ADX'].iloc[-1]:.1f}")

    # Relative strength
    print(f"\n  Relative Strength:")
    rs = calculate_relative_strength(ticker)
    for k, v in rs.items():
        print(f"    {k}: {v}")

    # Advanced patterns
    print(f"\n  Pattern Features:")
    df = add_advanced_pattern_features(df)
    print(f"    Consolidating:  {df['Consolidating'].iloc[-1]}")
    print(f"    Higher Lows:    {df['Higher_Lows'].iloc[-1]}")
    print(f"    Inside Day:     {df['Inside_Day'].iloc[-1]}")
    print(f"    ROC 5d:         {df['ROC_5'].iloc[-1]:.2f}%")

    print(f"\n  Enhanced features: {len(get_enhanced_feature_columns())} total")