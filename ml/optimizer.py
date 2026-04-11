"""
SwingEdge — Parameter Optimizer
Run this locally to find the optimal settings for YOUR market conditions.
Updates config/settings.py with optimized values.
"""

import yfinance as yf
import pandas as pd
import numpy as np
from itertools import product
import sys, os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def optimize_parameters():
    """
    Brute-force test every combination of stop/target/filter
    to find what actually works with real data.
    """
    print("=" * 70)
    print("  SwingEdge — Parameter Optimizer")
    print("  This will take 2-5 minutes. Finding the optimal edge...")
    print("=" * 70)

    tickers = [
        "AAPL", "MSFT", "GOOGL", "AMZN", "NVDA", "META", "TSLA",
        "JPM", "GS", "XOM", "CVX", "JNJ", "UNH", "PG", "KO",
        "HD", "WMT", "CAT", "BA", "COST",
    ]

    # Fetch all data
    all_data = {}
    for ticker in tickers:
        try:
            df = yf.Ticker(ticker).history(period="3y", interval="1d")
            if df.empty or len(df) < 300:
                continue
            df.index = pd.to_datetime(df.index).tz_localize(None)

            # Calculate indicators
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
            df["MACD_Cross"] = ((df["MACD"] > df["MACD_Sig"]) &
                                 (df["MACD"].shift(1) <= df["MACD_Sig"].shift(1))).astype(int)

            high_low = df["High"] - df["Low"]
            high_close = (df["High"] - df["Close"].shift(1)).abs()
            low_close = (df["Low"] - df["Close"].shift(1)).abs()
            tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
            df["ATR"] = tr.ewm(alpha=1/14, min_periods=14).mean()

            df["Vol_MA"] = df["Volume"].rolling(20).mean()
            df["Vol_Ratio"] = df["Volume"] / df["Vol_MA"]

            # EMA50 slope
            df["EMA50_Slope"] = df["EMA50"].pct_change(5) * 100

            all_data[ticker] = df
            print(f"  Loaded {ticker}: {len(df)} days")
        except Exception as e:
            print(f"  Skip {ticker}: {e}")

    if not all_data:
        print("  ERROR: No data loaded")
        return

    # Test combinations
    stop_multipliers = [1.0, 1.5, 2.0, 2.5]
    target_multipliers = [2.0, 2.5, 3.0, 3.5, 4.0]
    hold_days_list = [10, 15, 20]
    rsi_ranges = [(25, 45), (30, 50), (35, 55), (35, 65)]

    best_result = None
    best_pf = 0
    all_results = []

    print(f"\n  Testing {len(stop_multipliers) * len(target_multipliers) * len(hold_days_list) * len(rsi_ranges)} combinations...")

    for stop_mult, target_mult, hold_days, (rsi_low, rsi_high) in product(
        stop_multipliers, target_multipliers, hold_days_list, rsi_ranges
    ):
        if target_mult <= stop_mult:
            continue

        total_wins = 0
        total_losses = 0
        total_neutral = 0
        win_pcts = []
        loss_pcts = []

        for ticker, df in all_data.items():
            for i in range(200, len(df) - hold_days):
                close = df["Close"].iloc[i]
                ema20 = df["EMA20"].iloc[i]
                ema50 = df["EMA50"].iloc[i]
                ema200 = df["EMA200"].iloc[i]
                rsi = df["RSI"].iloc[i]
                atr = df["ATR"].iloc[i]
                vol_ratio = df["Vol_Ratio"].iloc[i]
                slope = df["EMA50_Slope"].iloc[i]

                if pd.isna(rsi) or pd.isna(atr) or pd.isna(ema200) or pd.isna(slope):
                    continue

                # ENTRY FILTER: uptrend + pullback + RSI in range
                if not (close > ema50 > ema200):
                    continue
                dist = ((close - ema20) / ema20) * 100
                if not (-3 <= dist <= 3):
                    continue
                if not (rsi_low <= rsi <= rsi_high):
                    continue
                if slope <= 0:
                    continue

                # Calculate stop and target
                stop = close - (atr * stop_mult)
                target = close + (atr * target_mult)

                # Simulate trade
                hit_target = False
                hit_stop = False

                for j in range(i + 1, min(i + hold_days + 1, len(df))):
                    if df["Low"].iloc[j] <= stop:
                        hit_stop = True
                        break
                    if df["High"].iloc[j] >= target:
                        hit_target = True
                        break

                if hit_target:
                    total_wins += 1
                    win_pcts.append(((target - close) / close) * 100)
                elif hit_stop:
                    total_losses += 1
                    loss_pcts.append(((stop - close) / close) * 100)
                else:
                    total_neutral += 1

        total = total_wins + total_losses + total_neutral
        if total < 30 or total_losses == 0:
            continue

        win_rate = total_wins / total * 100
        avg_win = np.mean(win_pcts) if win_pcts else 0
        avg_loss = abs(np.mean(loss_pcts)) if loss_pcts else 1
        profit_factor = (total_wins * avg_win) / (total_losses * avg_loss) if total_losses > 0 and avg_loss > 0 else 0
        expectancy = (win_rate/100 * avg_win) - ((100-win_rate)/100 * avg_loss)

        result = {
            "stop": stop_mult,
            "target": target_mult,
            "hold": hold_days,
            "rsi_range": f"{rsi_low}-{rsi_high}",
            "trades": total,
            "wins": total_wins,
            "losses": total_losses,
            "win_rate": round(win_rate, 1),
            "avg_win": round(avg_win, 2),
            "avg_loss": round(avg_loss, 2),
            "profit_factor": round(profit_factor, 2),
            "expectancy": round(expectancy, 3),
        }

        all_results.append(result)

        if profit_factor > best_pf and total >= 50:
            best_pf = profit_factor
            best_result = result

    # Sort by profit factor
    all_results.sort(key=lambda x: x["profit_factor"], reverse=True)

    print(f"\n{'=' * 70}")
    print(f"  TOP 10 PARAMETER COMBINATIONS")
    print(f"{'=' * 70}")
    print(f"  {'Stop':>5} {'Tgt':>5} {'Hold':>5} {'RSI':>8} {'Trades':>7} {'WinR%':>6} {'AvgW%':>6} {'AvgL%':>6} {'PF':>6} {'Exp%':>6}")
    print(f"  {'-'*65}")

    for r in all_results[:10]:
        print(f"  {r['stop']:>5.1f} {r['target']:>5.1f} {r['hold']:>5} {r['rsi_range']:>8} "
              f"{r['trades']:>7} {r['win_rate']:>5.1f}% {r['avg_win']:>5.2f}% {r['avg_loss']:>5.2f}% "
              f"{r['profit_factor']:>5.2f} {r['expectancy']:>5.3f}")

    if best_result:
        print(f"\n{'=' * 70}")
        print(f"  OPTIMAL PARAMETERS FOUND")
        print(f"{'=' * 70}")
        print(f"  Stop Loss:    {best_result['stop']}x ATR")
        print(f"  Target:       {best_result['target']}x ATR")
        print(f"  Hold Period:  {best_result['hold']} days")
        print(f"  RSI Range:    {best_result['rsi_range']}")
        print(f"  Win Rate:     {best_result['win_rate']}%")
        print(f"  Avg Win:      +{best_result['avg_win']}%")
        print(f"  Avg Loss:     -{best_result['avg_loss']}%")
        print(f"  Profit Factor: {best_result['profit_factor']}")
        print(f"  Expectancy:   {best_result['expectancy']}% per trade")
        print(f"  Trades:       {best_result['trades']}")

        print(f"\n  To apply these settings, update config/settings.py:")
        print(f"    ATR_MULTIPLIER_STOP = {best_result['stop']}")
        print(f"    ATR_MULTIPLIER_TARGET = {best_result['target']}")
        print(f"    SWING_HOLD_DAYS = {best_result['hold']}")
        print(f"    RSI_OVERSOLD = {best_result['rsi_range'].split('-')[0]}")
        print(f"    RSI_OVERBOUGHT = {best_result['rsi_range'].split('-')[1]}")

    # BONUS: Test with volume filter
    print(f"\n{'=' * 70}")
    print(f"  VOLUME FILTER IMPACT (using optimal params)")
    print(f"{'=' * 70}")

    if best_result:
        sm = best_result["stop"]
        tm = best_result["target"]
        hd = best_result["hold"]
        rl, rh = [int(x) for x in best_result["rsi_range"].split("-")]

        for vol_threshold in [1.0, 1.2, 1.3, 1.5, 2.0]:
            wins = losses = neutral = 0
            wp, lp = [], []

            for ticker, df in all_data.items():
                for i in range(200, len(df) - hd):
                    close = df["Close"].iloc[i]
                    ema20 = df["EMA20"].iloc[i]
                    ema50 = df["EMA50"].iloc[i]
                    ema200 = df["EMA200"].iloc[i]
                    rsi = df["RSI"].iloc[i]
                    atr = df["ATR"].iloc[i]
                    vol = df["Vol_Ratio"].iloc[i]
                    slope = df["EMA50_Slope"].iloc[i]

                    if pd.isna(rsi) or pd.isna(atr) or pd.isna(ema200) or pd.isna(slope):
                        continue
                    if not (close > ema50 > ema200 and -3 <= ((close-ema20)/ema20*100) <= 3):
                        continue
                    if not (rl <= rsi <= rh and slope > 0):
                        continue
                    if vol < vol_threshold:
                        continue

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
            if total < 10 or losses == 0:
                continue
            wr = wins/total*100
            aw = np.mean(wp) if wp else 0
            al = abs(np.mean(lp)) if lp else 1
            pf = (wins*aw)/(losses*al) if losses > 0 and al > 0 else 0
            print(f"  Vol >= {vol_threshold:.1f}x | Trades: {total:>5} | Win: {wr:>5.1f}% | PF: {pf:.2f}")


if __name__ == "__main__":
    optimize_parameters()