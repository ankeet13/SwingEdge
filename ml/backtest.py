"""
SwingEdge — Backtester
Tests signal accuracy on historical data to validate the strategy.
"""

import pandas as pd
import numpy as np
import sys, os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config.settings import (
    ATR_MULTIPLIER_STOP, ATR_MULTIPLIER_TARGET,
    RISK_REWARD_RATIO, MIN_CONFLUENCE_SCORE,
)
from signals.confluence import apply_all_indicators, score_setup
from ml.features import engineer_features, get_feature_columns


def backtest_stock(df: pd.DataFrame, min_score: float = 20.0,
                    hold_days: int = 10) -> dict:
    """
    Backtest SwingEdge signals on historical data for a single stock.
    
    Simulates entering trades when confluence score exceeds threshold,
    then measures outcome over the holding period.
    
    Args:
        df: Raw OHLCV DataFrame (will have indicators applied).
        min_score: Minimum confluence score to trigger a trade.
        hold_days: Maximum days to hold a position.
    
    Returns:
        Dict with backtest results and trade log.
    """
    if len(df) < 60:
        return {"error": "Need at least 60 rows for backtest"}

    df = apply_all_indicators(df)

    trades = []
    closes = df["Close"].values
    highs = df["High"].values
    lows = df["Low"].values
    atrs = df["ATR"].values if "ATR" in df.columns else np.full(len(df), 0.02) * closes
    dates = df.index

    # Walk through each day and check if we'd take a trade
    i = 50  # Start after enough data for indicators
    while i < len(df) - hold_days:
        # Score the setup at this point in time
        window = df.iloc[:i + 1].copy()
        result = score_setup(window)

        score = result["score"]
        verdict = result["verdict"]

        if score >= min_score and verdict in ("BUY", "STRONG_BUY", "LEAN_BULLISH"):
            entry_price = closes[i]
            entry_date = dates[i]
            atr = atrs[i] if not np.isnan(atrs[i]) else entry_price * 0.02

            stop_price = entry_price - (atr * ATR_MULTIPLIER_STOP)
            target_price = entry_price + (atr * ATR_MULTIPLIER_TARGET)

            # Simulate the trade
            exit_price = None
            exit_date = None
            exit_reason = None

            for j in range(i + 1, min(i + hold_days + 1, len(df))):
                # Check stop first (conservative)
                if lows[j] <= stop_price:
                    exit_price = stop_price
                    exit_date = dates[j]
                    exit_reason = "STOPPED_OUT"
                    break

                # Check target
                if highs[j] >= target_price:
                    exit_price = target_price
                    exit_date = dates[j]
                    exit_reason = "TARGET_HIT"
                    break

            # If neither hit, exit at close on last day
            if exit_price is None:
                exit_idx = min(i + hold_days, len(df) - 1)
                exit_price = closes[exit_idx]
                exit_date = dates[exit_idx]
                exit_reason = "TIME_EXIT"

            pnl_pct = ((exit_price - entry_price) / entry_price) * 100
            pnl_rr = (exit_price - entry_price) / (entry_price - stop_price) if entry_price != stop_price else 0

            trades.append({
                "entry_date": entry_date,
                "exit_date": exit_date,
                "entry_price": round(entry_price, 2),
                "exit_price": round(exit_price, 2),
                "stop_price": round(stop_price, 2),
                "target_price": round(target_price, 2),
                "pnl_pct": round(pnl_pct, 2),
                "pnl_rr": round(pnl_rr, 2),
                "exit_reason": exit_reason,
                "score": round(score, 1),
                "verdict": verdict,
                "hold_days": (exit_date - entry_date).days,
            })

            # Skip forward past this trade (no overlapping)
            i = df.index.get_loc(exit_date) + 1 if exit_date in df.index else i + hold_days
        else:
            i += 1

    # Compile results
    if not trades:
        return {
            "total_trades": 0,
            "message": f"No trades triggered above score {min_score}",
            "trades": [],
        }

    trades_df = pd.DataFrame(trades)

    wins = trades_df[trades_df["pnl_pct"] > 0]
    losses = trades_df[trades_df["pnl_pct"] <= 0]

    total_return = trades_df["pnl_pct"].sum()
    avg_win = wins["pnl_pct"].mean() if len(wins) > 0 else 0
    avg_loss = losses["pnl_pct"].mean() if len(losses) > 0 else 0
    win_rate = len(wins) / len(trades_df) * 100

    # Profit factor
    gross_profit = wins["pnl_pct"].sum() if len(wins) > 0 else 0
    gross_loss = abs(losses["pnl_pct"].sum()) if len(losses) > 0 else 1
    profit_factor = round(gross_profit / gross_loss, 2) if gross_loss > 0 else float("inf")

    # Max drawdown (sequential losses)
    cumulative = trades_df["pnl_pct"].cumsum()
    peak = cumulative.cummax()
    drawdown = cumulative - peak
    max_drawdown = round(drawdown.min(), 2)

    # Exit reason breakdown
    exit_breakdown = trades_df["exit_reason"].value_counts().to_dict()

    return {
        "total_trades": len(trades_df),
        "win_rate": round(win_rate, 1),
        "avg_win": round(avg_win, 2),
        "avg_loss": round(avg_loss, 2),
        "total_return": round(total_return, 2),
        "profit_factor": profit_factor,
        "max_drawdown": max_drawdown,
        "avg_hold_days": round(trades_df["hold_days"].mean(), 1),
        "avg_rr": round(trades_df["pnl_rr"].mean(), 2),
        "exit_breakdown": exit_breakdown,
        "trades": trades,
    }


def backtest_multi(tickers: list, period: str = "2y",
                    min_score: float = 20.0) -> dict:
    """
    Run backtest across multiple stocks and aggregate results.
    """
    from data.fetcher import fetch_single

    all_trades = []
    stock_results = {}

    for ticker in tickers:
        print(f"  Backtesting {ticker}...")
        df = fetch_single(ticker, period=period)

        if df.empty or len(df) < 60:
            print(f"    Skipped — insufficient data")
            continue

        result = backtest_stock(df, min_score=min_score)

        if result.get("total_trades", 0) > 0:
            stock_results[ticker] = {
                k: v for k, v in result.items() if k != "trades"
            }
            for trade in result["trades"]:
                trade["ticker"] = ticker
                all_trades.append(trade)
        else:
            print(f"    No trades triggered")

    if not all_trades:
        return {"message": "No trades across all stocks", "stocks": {}}

    trades_df = pd.DataFrame(all_trades)
    wins = trades_df[trades_df["pnl_pct"] > 0]
    losses = trades_df[trades_df["pnl_pct"] <= 0]

    gross_profit = wins["pnl_pct"].sum() if len(wins) > 0 else 0
    gross_loss = abs(losses["pnl_pct"].sum()) if len(losses) > 0 else 1

    return {
        "total_trades": len(trades_df),
        "win_rate": round(len(wins) / len(trades_df) * 100, 1),
        "total_return": round(trades_df["pnl_pct"].sum(), 2),
        "avg_return": round(trades_df["pnl_pct"].mean(), 2),
        "profit_factor": round(gross_profit / gross_loss, 2) if gross_loss > 0 else 0,
        "avg_hold_days": round(trades_df["hold_days"].mean(), 1),
        "best_trade": round(trades_df["pnl_pct"].max(), 2),
        "worst_trade": round(trades_df["pnl_pct"].min(), 2),
        "stocks": stock_results,
        "all_trades": all_trades,
    }


# ──────────────────────────────────────────────
# Quick test
# ──────────────────────────────────────────────
if __name__ == "__main__":
    from data.fetcher import fetch_single

    print("=" * 60)
    print("  SwingEdge — Backtest Engine Test")
    print("=" * 60)

    # Single stock backtest
    print("\n  Single stock backtest: AAPL (2 years)...")
    df = fetch_single("AAPL", period="2y")
    result = backtest_stock(df, min_score=15.0)

    print(f"\n  Results:")
    print(f"    Total Trades:  {result['total_trades']}")
    print(f"    Win Rate:      {result.get('win_rate', 0)}%")
    print(f"    Avg Win:       {result.get('avg_win', 0)}%")
    print(f"    Avg Loss:      {result.get('avg_loss', 0)}%")
    print(f"    Total Return:  {result.get('total_return', 0)}%")
    print(f"    Profit Factor: {result.get('profit_factor', 0)}")
    print(f"    Max Drawdown:  {result.get('max_drawdown', 0)}%")
    print(f"    Avg Hold:      {result.get('avg_hold_days', 0)} days")
    print(f"    Exit Types:    {result.get('exit_breakdown', {})}")

    if result.get("trades"):
        print(f"\n  Trade Log:")
        for t in result["trades"][:5]:
            emoji = "✅" if t["pnl_pct"] > 0 else "❌"
            print(f"    {emoji} {str(t['entry_date'])[:10]} → {str(t['exit_date'])[:10]} | "
                  f"${t['entry_price']} → ${t['exit_price']} | "
                  f"{t['pnl_pct']:+.2f}% | {t['exit_reason']} | Score: {t['score']}")

    # Multi-stock backtest
    print(f"\n{'─' * 60}")
    print(f"  Multi-stock backtest (3 stocks, 2 years)...")
    multi = backtest_multi(["AAPL", "MSFT", "BHP.AX"], period="2y", min_score=15.0)

    print(f"\n  Aggregate Results:")
    print(f"    Total Trades:  {multi['total_trades']}")
    print(f"    Win Rate:      {multi.get('win_rate', 0)}%")
    print(f"    Total Return:  {multi.get('total_return', 0)}%")
    print(f"    Profit Factor: {multi.get('profit_factor', 0)}")
    print(f"    Best Trade:    {multi.get('best_trade', 0)}%")
    print(f"    Worst Trade:   {multi.get('worst_trade', 0)}%")