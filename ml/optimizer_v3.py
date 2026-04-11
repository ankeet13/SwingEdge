"""
SwingEdge — Optimizer V3
Combines proven filters with ML to find the ultimate edge.
Tests: what if we ONLY take trades where both optimizer filters AND ML agree?
"""

import yfinance as yf
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import sys, os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def optimize_v3():
    print("=" * 70)
    print("  SwingEdge — Optimizer V3: Filter + ML Combined Edge")
    print("=" * 70)

    tickers = [
        "AAPL", "MSFT", "GOOGL", "AMZN", "NVDA", "META", "TSLA",
        "JPM", "GS", "XOM", "CVX", "JNJ", "UNH", "PG", "KO",
        "HD", "WMT", "CAT", "BA", "COST", "MRK", "ABBV",
        "CRM", "NKE", "MCD", "ORCL", "PEP", "LLY",
    ]

    all_data = {}
    for ticker in tickers:
        try:
            df = yf.Ticker(ticker).history(period="5y", interval="1d")
            if df.empty or len(df) < 500:
                continue
            df.index = pd.to_datetime(df.index).tz_localize(None)

            # All indicators
            df["EMA20"] = df["Close"].ewm(span=20).mean()
            df["EMA50"] = df["Close"].ewm(span=50).mean()
            df["EMA200"] = df["Close"].ewm(span=200).mean()

            delta = df["Close"].diff()
            gain = delta.where(delta > 0, 0)
            loss = -delta.where(delta < 0, 0)
            avg_gain = gain.ewm(alpha=1/14, min_periods=14).mean()
            avg_loss = loss.ewm(alpha=1/14, min_periods=14).mean()
            df["RSI"] = 100 - (100 / (1 + avg_gain / avg_loss))

            ema12 = df["Close"].ewm(span=12).mean()
            ema26 = df["Close"].ewm(span=26).mean()
            df["MACD"] = ema12 - ema26
            df["MACD_Sig"] = df["MACD"].ewm(span=9).mean()
            df["MACD_Hist"] = df["MACD"] - df["MACD_Sig"]
            df["MACD_Hist_Rising"] = (df["MACD_Hist"] > df["MACD_Hist"].shift(1)).astype(int)

            high_low = df["High"] - df["Low"]
            high_close = (df["High"] - df["Close"].shift(1)).abs()
            low_close = (df["Low"] - df["Close"].shift(1)).abs()
            tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
            df["ATR"] = tr.ewm(alpha=1/14, min_periods=14).mean()
            df["ATR_Pct"] = (df["ATR"] / df["Close"]) * 100

            df["Vol_MA"] = df["Volume"].rolling(20).mean()
            df["Vol_Ratio"] = df["Volume"] / df["Vol_MA"]

            df["EMA50_Slope"] = df["EMA50"].pct_change(5) * 100
            df["EMA20_Slope"] = df["EMA20"].pct_change(3) * 100

            # Bollinger
            df["BB_Mid"] = df["Close"].rolling(20).mean()
            bb_std = df["Close"].rolling(20).std()
            df["BB_Upper"] = df["BB_Mid"] + 2 * bb_std
            df["BB_Lower"] = df["BB_Mid"] - 2 * bb_std
            df["BB_PctB"] = (df["Close"] - df["BB_Lower"]) / (df["BB_Upper"] - df["BB_Lower"])
            df["BB_Width"] = ((df["BB_Upper"] - df["BB_Lower"]) / df["BB_Mid"]) * 100

            # Higher lows (multiple timeframes)
            df["HL_5"] = (df["Low"].rolling(5).min() > df["Low"].rolling(5).min().shift(5)).astype(int)
            df["HL_10"] = (df["Low"].rolling(10).min() > df["Low"].rolling(10).min().shift(10)).astype(int)
            df["HL_Score"] = df["HL_5"] + df["HL_10"]  # 0, 1, or 2

            # Stochastic
            low14 = df["Low"].rolling(14).min()
            high14 = df["High"].rolling(14).max()
            df["Stoch_K"] = ((df["Close"] - low14) / (high14 - low14)) * 100

            # Returns
            df["Ret_1d"] = df["Close"].pct_change(1)
            df["Ret_5d"] = df["Close"].pct_change(5)
            df["Ret_10d"] = df["Close"].pct_change(10)

            # Distance from EMAs
            df["Dist_EMA20"] = ((df["Close"] - df["EMA20"]) / df["EMA20"]) * 100
            df["Dist_EMA50"] = ((df["Close"] - df["EMA50"]) / df["EMA50"]) * 100

            # Body size
            df["Body_Pct"] = abs(df["Close"] - df["Open"]) / df["Open"] * 100
            df["Is_Green"] = (df["Close"] > df["Open"]).astype(int)

            # Consecutive green/red
            df["Green_Streak"] = df["Is_Green"].rolling(3).sum()

            all_data[ticker] = df
            print(f"  Loaded {ticker}: {len(df)} days")
        except Exception as e:
            print(f"  Skip {ticker}: {e}")

    print(f"\n  {len(all_data)} stocks loaded.")

    # ── Build training data with labels ──
    feature_cols = [
        "RSI", "MACD_Hist", "MACD_Hist_Rising", "ATR_Pct",
        "Vol_Ratio", "EMA50_Slope", "EMA20_Slope",
        "BB_PctB", "BB_Width", "HL_Score", "Stoch_K",
        "Ret_1d", "Ret_5d", "Ret_10d",
        "Dist_EMA20", "Dist_EMA50", "Body_Pct",
        "Is_Green", "Green_Streak",
    ]

    all_X = []
    all_y = []
    all_meta = []

    for ticker, df in all_data.items():
        for i in range(250, len(df) - 15):
            close = df["Close"].iloc[i]
            ema50 = df["EMA50"].iloc[i]
            ema200 = df["EMA200"].iloc[i]
            rsi = df["RSI"].iloc[i]
            atr = df["ATR"].iloc[i]
            slope = df["EMA50_Slope"].iloc[i]

            if pd.isna(rsi) or pd.isna(atr) or pd.isna(ema200) or pd.isna(slope):
                continue

            # PROVEN FILTER: uptrend + pullback + RSI range + slope
            if not (close > ema50 > ema200):
                continue
            dist = ((close - df["EMA20"].iloc[i]) / df["EMA20"].iloc[i]) * 100
            if not (-3 <= dist <= 3):
                continue
            if not (30 <= rsi <= 55):
                continue
            if slope <= 0:
                continue

            # Label: did price hit 2.5x ATR target before 1.5x ATR stop in 15 days?
            stop = close - atr * 1.5
            target = close + atr * 2.5

            hit_target = False
            hit_stop = False
            max_gain = 0

            for j in range(i + 1, min(i + 16, len(df))):
                if df["Low"].iloc[j] <= stop:
                    hit_stop = True
                    break
                if df["High"].iloc[j] >= target:
                    hit_target = True
                    break
                gain = ((df["High"].iloc[j] - close) / close) * 100
                max_gain = max(max_gain, gain)

            label = 1 if hit_target else 0

            # Collect features
            row = {}
            for col in feature_cols:
                val = df[col].iloc[i]
                row[col] = float(val) if not pd.isna(val) else 0
            
            all_X.append(row)
            all_y.append(label)
            all_meta.append({
                "ticker": ticker, "date": str(df.index[i].date()),
                "close": close, "hit_target": hit_target, "hit_stop": hit_stop,
                "max_gain": round(max_gain, 2),
            })

    X = pd.DataFrame(all_X)
    y = pd.Series(all_y)

    print(f"\n  Training samples: {len(X)}")
    print(f"  Base win rate: {y.mean():.1%}")

    # ── Train ML model ──
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)
    meta_test = all_meta[len(X_train):]

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    model = VotingClassifier(
        estimators=[
            ("rf", RandomForestClassifier(n_estimators=300, max_depth=10, min_samples_leaf=8, class_weight="balanced", random_state=42, n_jobs=-1)),
            ("gb", GradientBoostingClassifier(n_estimators=200, max_depth=6, learning_rate=0.03, min_samples_leaf=8, subsample=0.8, random_state=42)),
        ],
        voting="soft"
    )

    print("\n  Training ML model on pre-filtered data...")
    model.fit(X_train_s, y_train)

    y_proba = model.predict_proba(X_test_s)[:, 1]
    y_pred = model.predict(X_test_s)

    from sklearn.metrics import accuracy_score
    print(f"  Accuracy: {accuracy_score(y_test, y_pred):.1%}")
    print(f"  Base win rate (test): {y_test.mean():.1%}")

    # Feature importance
    rf = model.named_estimators_["rf"]
    imp = pd.Series(rf.feature_importances_, index=feature_cols).sort_values(ascending=False)
    print(f"\n  Top Features:")
    for feat, val in imp.head(10).items():
        bar = "█" * int(val * 50)
        print(f"    {feat:20s} {bar} ({val:.3f})")

    # ── Test different ML confidence thresholds ──
    print(f"\n{'=' * 70}")
    print(f"  ML CONFIDENCE THRESHOLD ANALYSIS")
    print(f"  Only take trades where ML agrees with optimizer filters")
    print(f"{'=' * 70}")
    print(f"  {'Threshold':>10} {'Trades':>7} {'Wins':>6} {'WinR%':>6} {'AvgGain':>8} {'PF':>6} {'Exp%':>7}")
    print(f"  {'─' * 55}")

    for threshold in [0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75]:
        mask = y_proba >= threshold
        if mask.sum() < 5:
            continue

        trades = mask.sum()
        wins = y_test[mask].sum()
        wr = wins / trades * 100
        
        # Calculate average gain for wins and losses
        win_gains = []
        loss_amounts = []
        for idx in range(len(y_test)):
            if not mask.iloc[idx] if isinstance(mask, pd.Series) else not mask[idx]:
                continue
            meta = meta_test[idx]
            if y_test.iloc[idx] == 1:
                # Approximate gain = 2.5x ATR as % 
                win_gains.append(meta.get("max_gain", 5.0))
            else:
                loss_amounts.append(3.0)  # Approximate 1.5x ATR loss

        avg_gain = np.mean(win_gains) if win_gains else 0
        avg_loss = np.mean(loss_amounts) if loss_amounts else 3.0
        pf = (len(win_gains) * avg_gain) / (len(loss_amounts) * avg_loss) if loss_amounts and avg_loss > 0 else 0
        exp = (wr/100 * avg_gain) - ((100-wr)/100 * avg_loss)

        marker = " ★★★" if pf >= 2.0 else " ★★" if pf >= 1.5 else " ★" if exp > 0 else ""
        print(f"  {threshold:>10.2f} {trades:>7} {int(wins):>6} {wr:>5.1f}% {avg_gain:>7.2f}% {pf:>5.2f} {exp:>6.2f}%{marker}")

    # ── Best threshold deep dive ──
    print(f"\n{'=' * 70}")
    print(f"  SWEET SPOT ANALYSIS")
    print(f"{'=' * 70}")
    
    best_threshold = 0.50
    best_pf = 0
    for t in [0.40, 0.45, 0.50, 0.55, 0.60, 0.65]:
        mask = y_proba >= t
        if mask.sum() < 10:
            continue
        wins = y_test[mask].sum()
        trades = mask.sum()
        wr = wins/trades*100
        win_g = [meta_test[i].get("max_gain", 5) for i in range(len(y_test)) if (mask[i] if isinstance(mask, np.ndarray) else mask.iloc[i]) and y_test.iloc[i] == 1]
        loss_g = [3.0 for i in range(len(y_test)) if (mask[i] if isinstance(mask, np.ndarray) else mask.iloc[i]) and y_test.iloc[i] == 0]
        ag = np.mean(win_g) if win_g else 0
        al = np.mean(loss_g) if loss_g else 3
        pf = (len(win_g)*ag)/(len(loss_g)*al) if loss_g and al > 0 else 0
        if pf > best_pf and trades >= 10:
            best_pf = pf
            best_threshold = t

    print(f"  Best ML threshold: {best_threshold}")
    print(f"  Best Profit Factor: {best_pf:.2f}")
    print(f"\n  Recommendation for config/settings.py:")
    print(f"    ML_MIN_CONFIDENCE = {best_threshold}")

    # ── Higher Lows Impact within ML-filtered trades ──
    print(f"\n{'=' * 70}")
    print(f"  HIGHER LOWS + ML COMBINED EDGE")
    print(f"{'=' * 70}")

    for hl_min in [0, 1, 2]:
        hl_col = X_test["HL_Score"] if "HL_Score" in X_test.columns else pd.Series(0, index=X_test.index)
        mask = (y_proba >= best_threshold) & (hl_col >= hl_min)
        if mask.sum() < 5:
            continue
        trades = mask.sum()
        wins = y_test[mask].sum()
        wr = wins/trades*100
        print(f"  HL >= {hl_min} + ML >= {best_threshold}: {trades} trades, {wr:.1f}% win rate")


if __name__ == "__main__":
    optimize_v3()