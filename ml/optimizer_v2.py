"""
SwingEdge — Deep Parameter Optimizer V2
Tests multi-factor filters to find the highest quality setups.
Focus: fewer trades, higher win rate, positive expectancy.
"""

import yfinance as yf
import pandas as pd
import numpy as np
import sys, os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def optimize_v2():
    print("=" * 70)
    print("  SwingEdge — Deep Optimizer V2")
    print("  Finding the HIGHEST QUALITY setups only")
    print("=" * 70)

    tickers = [
        "AAPL", "MSFT", "GOOGL", "AMZN", "NVDA", "META", "TSLA",
        "JPM", "GS", "XOM", "CVX", "JNJ", "UNH", "PG", "KO",
        "HD", "WMT", "CAT", "BA", "COST",
    ]

    all_data = {}
    for ticker in tickers:
        try:
            df = yf.Ticker(ticker).history(period="3y", interval="1d")
            if df.empty or len(df) < 300:
                continue
            df.index = pd.to_datetime(df.index).tz_localize(None)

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
            df["MACD_Cross"] = ((df["MACD"] > df["MACD_Sig"]) &
                                 (df["MACD"].shift(1) <= df["MACD_Sig"].shift(1))).astype(int)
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

            # Higher lows (accumulation signal)
            df["Higher_Low"] = (df["Low"].rolling(5).min() > df["Low"].rolling(5).min().shift(5)).astype(int)

            # Green candle
            df["Is_Green"] = (df["Close"] > df["Open"]).astype(int)
            df["Green_Streak"] = df["Is_Green"].rolling(3).sum()

            all_data[ticker] = df
            print(f"  Loaded {ticker}: {len(df)} days")
        except Exception as e:
            print(f"  Skip {ticker}: {e}")

    print(f"\n  Loaded {len(all_data)} stocks. Testing filter combinations...\n")

    # Fixed stop/target based on V1 findings
    # Test with the positive-expectancy params: 1.5 stop, 2.0 target
    configs = [
        {"stop": 1.5, "target": 2.0, "hold": 15, "label": "Tight (1.5/2.0/15d)"},
        {"stop": 1.5, "target": 2.5, "hold": 15, "label": "Tight+ (1.5/2.5/15d)"},
        {"stop": 2.0, "target": 2.5, "hold": 20, "label": "Medium (2.0/2.5/20d)"},
        {"stop": 2.0, "target": 3.0, "hold": 20, "label": "Wide (2.0/3.0/20d)"},
    ]

    for config in configs:
        sm = config["stop"]
        tm = config["target"]
        hd = config["hold"]

        print(f"\n{'─' * 70}")
        print(f"  Config: {config['label']}")
        print(f"{'─' * 70}")

        # Define filter combinations
        filter_sets = {
            "01_Baseline (uptrend only)": lambda df, i: (
                df["Close"].iloc[i] > df["EMA50"].iloc[i] > df["EMA200"].iloc[i]
            ),
            "02_+ Pullback EMA20": lambda df, i: (
                df["Close"].iloc[i] > df["EMA50"].iloc[i] > df["EMA200"].iloc[i] and
                -3 <= ((df["Close"].iloc[i] - df["EMA20"].iloc[i]) / df["EMA20"].iloc[i] * 100) <= 2
            ),
            "03_+ RSI 35-50": lambda df, i: (
                df["Close"].iloc[i] > df["EMA50"].iloc[i] > df["EMA200"].iloc[i] and
                -3 <= ((df["Close"].iloc[i] - df["EMA20"].iloc[i]) / df["EMA20"].iloc[i] * 100) <= 2 and
                35 <= df["RSI"].iloc[i] <= 50
            ),
            "04_+ EMA50 slope > 0": lambda df, i: (
                df["Close"].iloc[i] > df["EMA50"].iloc[i] > df["EMA200"].iloc[i] and
                -3 <= ((df["Close"].iloc[i] - df["EMA20"].iloc[i]) / df["EMA20"].iloc[i] * 100) <= 2 and
                35 <= df["RSI"].iloc[i] <= 50 and
                df["EMA50_Slope"].iloc[i] > 0
            ),
            "05_+ MACD histogram rising": lambda df, i: (
                df["Close"].iloc[i] > df["EMA50"].iloc[i] > df["EMA200"].iloc[i] and
                -3 <= ((df["Close"].iloc[i] - df["EMA20"].iloc[i]) / df["EMA20"].iloc[i] * 100) <= 2 and
                35 <= df["RSI"].iloc[i] <= 50 and
                df["EMA50_Slope"].iloc[i] > 0 and
                df["MACD_Hist_Rising"].iloc[i] == 1
            ),
            "06_+ Volume > 1.0x": lambda df, i: (
                df["Close"].iloc[i] > df["EMA50"].iloc[i] > df["EMA200"].iloc[i] and
                -3 <= ((df["Close"].iloc[i] - df["EMA20"].iloc[i]) / df["EMA20"].iloc[i] * 100) <= 2 and
                35 <= df["RSI"].iloc[i] <= 50 and
                df["EMA50_Slope"].iloc[i] > 0 and
                df["MACD_Hist_Rising"].iloc[i] == 1 and
                df["Vol_Ratio"].iloc[i] >= 1.0
            ),
            "07_+ Higher lows": lambda df, i: (
                df["Close"].iloc[i] > df["EMA50"].iloc[i] > df["EMA200"].iloc[i] and
                -3 <= ((df["Close"].iloc[i] - df["EMA20"].iloc[i]) / df["EMA20"].iloc[i] * 100) <= 2 and
                35 <= df["RSI"].iloc[i] <= 50 and
                df["EMA50_Slope"].iloc[i] > 0 and
                df["MACD_Hist_Rising"].iloc[i] == 1 and
                df["Higher_Low"].iloc[i] == 1
            ),
            "08_+ Green candle": lambda df, i: (
                df["Close"].iloc[i] > df["EMA50"].iloc[i] > df["EMA200"].iloc[i] and
                -3 <= ((df["Close"].iloc[i] - df["EMA20"].iloc[i]) / df["EMA20"].iloc[i] * 100) <= 2 and
                35 <= df["RSI"].iloc[i] <= 50 and
                df["EMA50_Slope"].iloc[i] > 0 and
                df["MACD_Hist_Rising"].iloc[i] == 1 and
                df["Is_Green"].iloc[i] == 1
            ),
            "09_+ BB below 0.5": lambda df, i: (
                df["Close"].iloc[i] > df["EMA50"].iloc[i] > df["EMA200"].iloc[i] and
                -3 <= ((df["Close"].iloc[i] - df["EMA20"].iloc[i]) / df["EMA20"].iloc[i] * 100) <= 2 and
                35 <= df["RSI"].iloc[i] <= 50 and
                df["EMA50_Slope"].iloc[i] > 0 and
                df["MACD_Hist_Rising"].iloc[i] == 1 and
                df["BB_PctB"].iloc[i] < 0.5
            ),
            "10_ULTIMATE: all filters": lambda df, i: (
                df["Close"].iloc[i] > df["EMA50"].iloc[i] > df["EMA200"].iloc[i] and
                -3 <= ((df["Close"].iloc[i] - df["EMA20"].iloc[i]) / df["EMA20"].iloc[i] * 100) <= 2 and
                35 <= df["RSI"].iloc[i] <= 50 and
                df["EMA50_Slope"].iloc[i] > 0 and
                df["MACD_Hist_Rising"].iloc[i] == 1 and
                df["Vol_Ratio"].iloc[i] >= 1.0 and
                df["Higher_Low"].iloc[i] == 1 and
                df["Is_Green"].iloc[i] == 1 and
                df["BB_PctB"].iloc[i] < 0.5
            ),
            "11_ALT: RSI 30-45 + MACD cross": lambda df, i: (
                df["Close"].iloc[i] > df["EMA50"].iloc[i] > df["EMA200"].iloc[i] and
                -3 <= ((df["Close"].iloc[i] - df["EMA20"].iloc[i]) / df["EMA20"].iloc[i] * 100) <= 2 and
                30 <= df["RSI"].iloc[i] <= 45 and
                df["MACD_Cross"].iloc[i] == 1
            ),
            "12_ALT: strong up + RSI<45 + green": lambda df, i: (
                df["Close"].iloc[i] > df["EMA20"].iloc[i] > df["EMA50"].iloc[i] > df["EMA200"].iloc[i] and
                df["RSI"].iloc[i] < 45 and
                df["Is_Green"].iloc[i] == 1 and
                df["EMA50_Slope"].iloc[i] > 0.2
            ),
            "13_ALT: low vol + uptrend + RSI<50": lambda df, i: (
                df["Close"].iloc[i] > df["EMA50"].iloc[i] > df["EMA200"].iloc[i] and
                df["ATR_Pct"].iloc[i] < 2.5 and
                df["RSI"].iloc[i] < 50 and
                df["EMA50_Slope"].iloc[i] > 0
            ),
        }

        print(f"  {'Filter':<40} {'Trades':>7} {'WinR%':>6} {'AvgW%':>7} {'AvgL%':>7} {'PF':>6} {'Exp%':>7}")
        print(f"  {'─' * 83}")

        for filter_name, filter_fn in filter_sets.items():
            wins = losses = neutral = 0
            wp, lp = [], []

            for ticker, df in all_data.items():
                for i in range(200, len(df) - hd):
                    try:
                        if pd.isna(df["RSI"].iloc[i]) or pd.isna(df["ATR"].iloc[i]):
                            continue
                        if not filter_fn(df, i):
                            continue
                    except:
                        continue

                    close = df["Close"].iloc[i]
                    atr = df["ATR"].iloc[i]
                    stop = close - atr * sm
                    target = close + atr * tm

                    for j in range(i+1, min(i+hd+1, len(df))):
                        if df["Low"].iloc[j] <= stop:
                            losses += 1
                            lp.append(((stop-close)/close)*100)
                            break
                        if df["High"].iloc[j] >= target:
                            wins += 1
                            wp.append(((target-close)/close)*100)
                            break
                    else:
                        neutral += 1

            total = wins + losses + neutral
            if total < 5:
                print(f"  {filter_name:<40} {'<5 trades':>7}")
                continue

            wr = wins/total*100
            aw = np.mean(wp) if wp else 0
            al = abs(np.mean(lp)) if lp else 1
            pf = (wins*aw)/(losses*al) if losses > 0 and al > 0 else 999
            exp = (wr/100*aw) - ((100-wr)/100*al)

            marker = " ★" if exp > 0 and total >= 20 else ""
            print(f"  {filter_name:<40} {total:>7} {wr:>5.1f}% {aw:>6.2f}% {al:>6.2f}% {pf:>5.2f} {exp:>6.3f}{marker}")


if __name__ == "__main__":
    optimize_v2()