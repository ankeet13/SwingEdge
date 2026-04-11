"""
SwingEdge — Final Optimizer
Finds the PROVEN profitable combination with the CORRECT target/stop math.
"""

import yfinance as yf
import pandas as pd
import numpy as np
import sys, os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def optimize_final():
    print("=" * 70)
    print("  SwingEdge — FINAL Optimizer")
    print("  Focus: positive expectancy with CORRECT risk/reward math")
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

            high_low = df["High"] - df["Low"]
            high_close = (df["High"] - df["Close"].shift(1)).abs()
            low_close = (df["Low"] - df["Close"].shift(1)).abs()
            tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
            df["ATR"] = tr.ewm(alpha=1/14, min_periods=14).mean()
            df["ATR_Pct"] = (df["ATR"] / df["Close"]) * 100

            df["Vol_MA"] = df["Volume"].rolling(20).mean()
            df["Vol_Ratio"] = df["Volume"] / df["Vol_MA"]
            df["EMA50_Slope"] = df["EMA50"].pct_change(5) * 100

            df["HL_5"] = (df["Low"].rolling(5).min() > df["Low"].rolling(5).min().shift(5)).astype(int)
            df["Is_Green"] = (df["Close"] > df["Open"]).astype(int)

            all_data[ticker] = df
            print(f"  Loaded {ticker}: {len(df)} days")
        except Exception as e:
            print(f"  Skip {ticker}: {e}")

    print(f"\n  {len(all_data)} stocks loaded.\n")

    # ── Test THE proven combos with correct math ──
    print("=" * 70)
    print("  PART 1: Finding the ACTUAL positive expectancy setup")
    print("  Testing realistic target/stop combinations")
    print("=" * 70)

    combos = [
        # (stop_mult, target_mult, hold_days, label)
        (1.0, 1.5, 10, "Scalp: 1.0/1.5/10d"),
        (1.0, 2.0, 10, "Tight: 1.0/2.0/10d"),
        (1.0, 2.0, 15, "Tight: 1.0/2.0/15d"),
        (1.5, 2.0, 10, "Med: 1.5/2.0/10d"),
        (1.5, 2.0, 15, "Med: 1.5/2.0/15d"),
        (1.5, 2.0, 20, "Med: 1.5/2.0/20d"),
        (1.5, 2.5, 15, "Med+: 1.5/2.5/15d"),
        (2.0, 2.5, 15, "Wide: 2.0/2.5/15d"),
        (2.0, 2.5, 20, "Wide: 2.0/2.5/20d"),
        (2.0, 3.0, 20, "Wide+: 2.0/3.0/20d"),
    ]

    # Filter sets to test with each combo
    filter_configs = {
        "A: Uptrend only": lambda df, i: (
            df["Close"].iloc[i] > df["EMA50"].iloc[i] > df["EMA200"].iloc[i] and
            df["EMA50_Slope"].iloc[i] > 0
        ),
        "B: + Pullback": lambda df, i: (
            df["Close"].iloc[i] > df["EMA50"].iloc[i] > df["EMA200"].iloc[i] and
            df["EMA50_Slope"].iloc[i] > 0 and
            -3 <= ((df["Close"].iloc[i] - df["EMA20"].iloc[i]) / df["EMA20"].iloc[i] * 100) <= 2
        ),
        "C: + RSI 35-55": lambda df, i: (
            df["Close"].iloc[i] > df["EMA50"].iloc[i] > df["EMA200"].iloc[i] and
            df["EMA50_Slope"].iloc[i] > 0 and
            -3 <= ((df["Close"].iloc[i] - df["EMA20"].iloc[i]) / df["EMA20"].iloc[i] * 100) <= 2 and
            35 <= df["RSI"].iloc[i] <= 55
        ),
        "D: + Higher Lows": lambda df, i: (
            df["Close"].iloc[i] > df["EMA50"].iloc[i] > df["EMA200"].iloc[i] and
            df["EMA50_Slope"].iloc[i] > 0 and
            -3 <= ((df["Close"].iloc[i] - df["EMA20"].iloc[i]) / df["EMA20"].iloc[i] * 100) <= 2 and
            35 <= df["RSI"].iloc[i] <= 55 and
            df["HL_5"].iloc[i] == 1
        ),
        "E: + Low Vol": lambda df, i: (
            df["Close"].iloc[i] > df["EMA50"].iloc[i] > df["EMA200"].iloc[i] and
            df["EMA50_Slope"].iloc[i] > 0 and
            -3 <= ((df["Close"].iloc[i] - df["EMA20"].iloc[i]) / df["EMA20"].iloc[i] * 100) <= 2 and
            35 <= df["RSI"].iloc[i] <= 55 and
            df["ATR_Pct"].iloc[i] < 2.5
        ),
        "F: HL + Low Vol": lambda df, i: (
            df["Close"].iloc[i] > df["EMA50"].iloc[i] > df["EMA200"].iloc[i] and
            df["EMA50_Slope"].iloc[i] > 0 and
            -3 <= ((df["Close"].iloc[i] - df["EMA20"].iloc[i]) / df["EMA20"].iloc[i] * 100) <= 2 and
            35 <= df["RSI"].iloc[i] <= 55 and
            df["HL_5"].iloc[i] == 1 and
            df["ATR_Pct"].iloc[i] < 2.5
        ),
    }

    # Track best overall
    best_combo = None
    best_exp = -999

    for sm, tm, hd, label in combos:
        breakeven_wr = (sm / (sm + tm)) * 100

        for fname, ffn in filter_configs.items():
            wins = losses = neutral = 0
            win_pcts = []
            loss_pcts = []

            for ticker, df in all_data.items():
                for i in range(250, len(df) - hd):
                    try:
                        if pd.isna(df["RSI"].iloc[i]) or pd.isna(df["ATR"].iloc[i]):
                            continue
                        if not ffn(df, i):
                            continue
                    except:
                        continue

                    close = df["Close"].iloc[i]
                    atr = df["ATR"].iloc[i]
                    stop = close - atr * sm
                    target = close + atr * tm

                    for j in range(i + 1, min(i + hd + 1, len(df))):
                        if df["Low"].iloc[j] <= stop:
                            losses += 1
                            loss_pcts.append(((stop - close) / close) * 100)
                            break
                        if df["High"].iloc[j] >= target:
                            wins += 1
                            win_pcts.append(((target - close) / close) * 100)
                            break
                    else:
                        # Time exit — use closing price
                        exit_price = df["Close"].iloc[min(i + hd, len(df) - 1)]
                        pnl = ((exit_price - close) / close) * 100
                        if pnl > 0:
                            wins += 1
                            win_pcts.append(pnl)
                        else:
                            losses += 1
                            loss_pcts.append(pnl)

            total = wins + losses
            if total < 20:
                continue

            wr = wins / total * 100
            aw = np.mean(win_pcts) if win_pcts else 0
            al = abs(np.mean(loss_pcts)) if loss_pcts else 1
            pf = (wins * aw) / (losses * al) if losses > 0 and al > 0 else 0
            exp = (wr / 100 * aw) - ((100 - wr) / 100 * al)

            if exp > best_exp and total >= 30:
                best_exp = exp
                best_combo = {
                    "stop": sm, "target": tm, "hold": hd,
                    "filter": fname, "trades": total,
                    "wr": wr, "aw": aw, "al": al,
                    "pf": pf, "exp": exp, "label": label,
                }

            marker = " ★★★" if exp > 0.5 else " ★★" if exp > 0.2 else " ★" if exp > 0 else ""
            if exp > 0 or fname == "A: Uptrend only":
                print(f"  {label:22s} {fname:20s} | n={total:>5} WR={wr:>5.1f}% "
                      f"AvgW={aw:>5.2f}% AvgL={al:>5.2f}% PF={pf:>5.2f} Exp={exp:>6.3f}%{marker}")

    if best_combo:
        print(f"\n{'=' * 70}")
        print(f"  ★ BEST COMBINATION FOUND ★")
        print(f"{'=' * 70}")
        print(f"  Config:        {best_combo['label']}")
        print(f"  Filter:        {best_combo['filter']}")
        print(f"  Stop:          {best_combo['stop']}x ATR")
        print(f"  Target:        {best_combo['target']}x ATR")
        print(f"  Hold:          {best_combo['hold']} days")
        print(f"  Trades:        {best_combo['trades']}")
        print(f"  Win Rate:      {best_combo['wr']:.1f}%")
        print(f"  Avg Win:       +{best_combo['aw']:.2f}%")
        print(f"  Avg Loss:      -{best_combo['al']:.2f}%")
        print(f"  Profit Factor: {best_combo['pf']:.2f}")
        print(f"  Expectancy:    {best_combo['exp']:.3f}% per trade")
        print(f"\n  UPDATE config/settings.py:")
        print(f"    ATR_MULTIPLIER_STOP = {best_combo['stop']}")
        print(f"    ATR_MULTIPLIER_TARGET = {best_combo['target']}")
        print(f"    SWING_HOLD_DAYS = {best_combo['hold']}")


if __name__ == "__main__":
    optimize_final()