"""
SwingEdge — ML Feature Engineering
Converts indicator data into features for the ML model.
"""

import pandas as pd
import numpy as np
import sys, os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config.settings import ATR_MULTIPLIER_TARGET, RISK_REWARD_RATIO


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create ML features from indicator-enriched dataframe.
    Each row becomes a potential trade setup with measurable outcome.
    
    Features capture the STATE at each candle.
    Label captures whether a swing trade from that point was PROFITABLE.
    """
    df = df.copy()

    # ── Price-based features ──
    df["Returns_1d"] = df["Close"].pct_change(1)
    df["Returns_5d"] = df["Close"].pct_change(5)
    df["Returns_10d"] = df["Close"].pct_change(10)

    # Distance from key MAs (normalised)
    for ma in ["EMA_20", "EMA_50", "EMA_200", "SMA_50"]:
        if ma in df.columns:
            df[f"Dist_{ma}"] = ((df["Close"] - df[ma]) / df[ma]) * 100

    # ── Trend features ──
    if "Trend_Score" in df.columns:
        df["Trend_Feat"] = df["Trend_Score"]
    if "EMA50_Slope" in df.columns:
        df["EMA_Slope_Feat"] = df["EMA50_Slope"]

    # ── Momentum features ──
    if "RSI" in df.columns:
        df["RSI_Feat"] = df["RSI"]
        df["RSI_Change"] = df["RSI"].diff(3)  # RSI momentum
    if "MACD_Hist" in df.columns:
        df["MACD_Hist_Feat"] = df["MACD_Hist"]
        df["MACD_Hist_Change"] = df["MACD_Hist"].diff(3)
    if "Stoch_K" in df.columns:
        df["Stoch_Feat"] = df["Stoch_K"]

    # ── Volatility features ──
    if "BB_PctB" in df.columns:
        df["BB_PctB_Feat"] = df["BB_PctB"]
    if "BB_Width" in df.columns:
        df["BB_Width_Feat"] = df["BB_Width"]
    if "ATR_Pct" in df.columns:
        df["ATR_Pct_Feat"] = df["ATR_Pct"]
    if "Squeeze" in df.columns:
        df["Squeeze_Feat"] = df["Squeeze"].astype(int)

    # ── Volume features ──
    if "Vol_Ratio" in df.columns:
        df["Vol_Ratio_Feat"] = df["Vol_Ratio"]
    if "OBV_Slope" in df.columns:
        # Normalise OBV slope relative to volume
        vol_ma = df.get("Vol_MA", pd.Series(1, index=df.index))
        df["OBV_Slope_Norm"] = df["OBV_Slope"] / vol_ma.replace(0, 1)

    # ── Candle pattern features ──
    df["Body_Size"] = abs(df["Close"] - df["Open"]) / df["Open"] * 100
    df["Upper_Wick"] = (df["High"] - df[["Open", "Close"]].max(axis=1)) / df["Open"] * 100
    df["Lower_Wick"] = (df[["Open", "Close"]].min(axis=1) - df["Low"]) / df["Open"] * 100
    df["Is_Green"] = (df["Close"] > df["Open"]).astype(int)

    # ── Consecutive candle features ──
    df["Green_Streak"] = _streak(df["Is_Green"], 1)
    df["Red_Streak"] = _streak(df["Is_Green"], 0)

    return df


def create_labels(df: pd.DataFrame, forward_days: int = 10,
                   target_pct: float = None, stop_pct: float = None) -> pd.DataFrame:
    """
    Create trade outcome labels with magnitude.
    
    Label:
      1 = price reached target before stop (profitable swing)
      0 = price hit stop or didn't reach target
    
    Also creates Forward_Return for regression analysis.
    """
    df = df.copy()
    df["Label"] = np.nan
    df["Forward_Return"] = np.nan
    df["Win_Magnitude"] = np.nan

    closes = df["Close"].values
    highs = df["High"].values
    lows = df["Low"].values
    atrs = df["ATR"].values if "ATR" in df.columns else np.full(len(df), 0.02) * closes

    for i in range(len(df) - forward_days):
        entry = closes[i]
        atr = atrs[i] if not np.isnan(atrs[i]) else entry * 0.02

        if target_pct is not None:
            target = entry * (1 + target_pct / 100)
        else:
            target = entry + (atr * ATR_MULTIPLIER_TARGET)

        if stop_pct is not None:
            stop = entry * (1 - stop_pct / 100)
        else:
            stop = entry - (atr * 1.5)

        hit_target = False
        hit_stop = False
        max_gain = 0

        for j in range(i + 1, min(i + forward_days + 1, len(df))):
            gain_pct = ((highs[j] - entry) / entry) * 100
            max_gain = max(max_gain, gain_pct)

            if highs[j] >= target:
                hit_target = True
                break
            if lows[j] <= stop:
                hit_stop = True
                break

        future_close = closes[min(i + forward_days, len(df) - 1)]
        df.iloc[i, df.columns.get_loc("Forward_Return")] = ((future_close - entry) / entry) * 100
        df.iloc[i, df.columns.get_loc("Win_Magnitude")] = max_gain

        if hit_target:
            df.iloc[i, df.columns.get_loc("Label")] = 1
        else:
            df.iloc[i, df.columns.get_loc("Label")] = 0

    return df


def get_feature_columns() -> list:
    """Return the list of feature column names used by the model."""
    return [
        "Trend_Feat", "EMA_Slope_Feat",
        "Dist_EMA_20", "Dist_EMA_50",
        "RSI_Feat", "RSI_Change",
        "MACD_Hist_Feat", "MACD_Hist_Change",
        "Stoch_Feat",
        "BB_PctB_Feat", "BB_Width_Feat", "ATR_Pct_Feat", "Squeeze_Feat",
        "Vol_Ratio_Feat", "OBV_Slope_Norm",
        "Body_Size", "Upper_Wick", "Lower_Wick", "Is_Green",
        "Green_Streak", "Red_Streak",
        "Returns_1d", "Returns_5d", "Returns_10d",
    ]


def prepare_training_data(df: pd.DataFrame) -> tuple:
    """
    Prepare X (features) and y (labels) for model training.
    
    Returns:
        (X, y) tuple of DataFrames/Series, with NaN rows dropped.
    """
    feature_cols = get_feature_columns()

    # Only use columns that exist
    available = [c for c in feature_cols if c in df.columns]
    missing = [c for c in feature_cols if c not in df.columns]
    if missing:
        print(f"  [WARN] Missing features: {missing}")

    if "Label" not in df.columns:
        print("  [ERROR] No labels — run create_labels() first")
        return pd.DataFrame(), pd.Series()

    subset = df[available + ["Label"]].dropna()

    X = subset[available]
    y = subset["Label"]

    return X, y


def _streak(series: pd.Series, value: int) -> pd.Series:
    """Count consecutive occurrences of a value."""
    groups = (series != value).cumsum()
    streaks = series.groupby(groups).cumsum()
    return streaks


# ──────────────────────────────────────────────
# Quick test
# ──────────────────────────────────────────────
if __name__ == "__main__":
    from data.fetcher import fetch_single
    from signals.confluence import apply_all_indicators

    print("=" * 60)
    print("  SwingEdge — Feature Engineering Test")
    print("=" * 60)

    df = fetch_single("AAPL", period="2y")
    print(f"\n  Raw data: {len(df)} rows")

    df = apply_all_indicators(df)
    df = engineer_features(df)
    df = create_labels(df)

    print(f"  After features: {df.shape[1]} columns")

    X, y = prepare_training_data(df)
    print(f"\n  Training data:")
    print(f"    Features: {X.shape}")
    print(f"    Labels:   {y.shape}")
    print(f"    Win rate:  {y.mean()*100:.1f}% ({int(y.sum())}/{len(y)} trades)")
    print(f"\n  Feature columns:")
    for col in X.columns:
        print(f"    {col}: min={X[col].min():.2f}, max={X[col].max():.2f}, mean={X[col].mean():.2f}")