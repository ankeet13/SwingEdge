"""
SwingEdge — Monte Carlo Simulation
Runs thousands of simulated price paths to estimate probability distributions
for reaching targets within timeframes.
"""

import numpy as np
import pandas as pd
import sys, os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def simulate_paths(current_price: float, daily_return_mean: float,
                    daily_return_std: float, days: int = 20,
                    n_simulations: int = 5000) -> np.ndarray:
    """
    Generate Monte Carlo price paths using geometric Brownian motion.
    
    Returns:
        Array of shape (n_simulations, days) with simulated prices.
    """
    dt = 1
    paths = np.zeros((n_simulations, days))
    paths[:, 0] = current_price

    for t in range(1, days):
        random_returns = np.random.normal(daily_return_mean, daily_return_std, n_simulations)
        paths[:, t] = paths[:, t-1] * (1 + random_returns)

    return paths


def run_monte_carlo(df: pd.DataFrame, entry: float, stop: float,
                     targets: list, days: int = 20,
                     n_simulations: int = 5000) -> dict:
    """
    Run Monte Carlo simulation to estimate probabilities of hitting
    each target and stop loss within the timeframe.
    
    Args:
        df: Historical price DataFrame with Close column.
        entry: Entry price.
        stop: Stop loss price.
        targets: List of target price dicts with 'price' key.
        days: Simulation horizon in trading days.
        n_simulations: Number of paths to simulate.
    
    Returns:
        Dict with probability estimates for each outcome.
    """
    if df.empty or len(df) < 30:
        return {"error": "Insufficient data for simulation"}

    # Calculate historical return statistics
    returns = df["Close"].pct_change().dropna()
    
    # Use recent returns (last 60 days) for more relevant statistics
    recent = returns.tail(60)
    mean_return = float(recent.mean())
    std_return = float(recent.std())

    # Adjust for any detected trend bias
    if "EMA_20" in df.columns and "EMA_50" in df.columns:
        ema20 = float(df["EMA_20"].iloc[-1])
        ema50 = float(df["EMA_50"].iloc[-1])
        if ema20 > ema50:
            # Uptrend — slight positive bias
            mean_return = max(mean_return, abs(mean_return) * 0.3)
        elif ema20 < ema50:
            # Downtrend — slight negative bias
            mean_return = min(mean_return, -abs(mean_return) * 0.3)

    current_price = float(df["Close"].iloc[-1])

    # Run simulation
    paths = simulate_paths(current_price, mean_return, std_return, days, n_simulations)

    # Analyze outcomes
    target_prices = [t.get("price", 0) for t in targets if t.get("price", 0) > 0]

    results = {
        "simulations": n_simulations,
        "days": days,
        "mean_return": round(mean_return * 100, 4),
        "volatility": round(std_return * 100, 4),
    }

    # Probability of hitting stop loss
    stop_hit = 0
    for path in paths:
        if np.any(path <= stop):
            stop_hit += 1
    results["prob_stop_loss"] = round(stop_hit / n_simulations * 100, 1)

    # Probability of hitting each target
    target_probs = []
    for i, tp in enumerate(target_prices):
        hits = 0
        days_to_hit = []
        for path in paths:
            hit_indices = np.where(path >= tp)[0]
            stop_indices = np.where(path <= stop)[0]

            if len(hit_indices) > 0:
                hit_day = hit_indices[0]
                # Only count if target hit BEFORE stop
                if len(stop_indices) == 0 or hit_day < stop_indices[0]:
                    hits += 1
                    days_to_hit.append(hit_day + 1)

        prob = round(hits / n_simulations * 100, 1)
        avg_days = round(np.mean(days_to_hit), 1) if days_to_hit else days
        median_days = int(np.median(days_to_hit)) if days_to_hit else days

        target_probs.append({
            "tier": i + 1,
            "price": tp,
            "probability": prob,
            "avg_days": avg_days,
            "median_days": median_days,
            "best_case_days": int(min(days_to_hit)) if days_to_hit else days,
        })

    results["targets"] = target_probs

    # Expected value calculation
    # EV = (prob_win * avg_win) - (prob_lose * avg_loss)
    if target_probs:
        t1 = target_probs[0]
        win_pct = t1["probability"] / 100
        loss_pct = results["prob_stop_loss"] / 100
        win_amount = ((t1["price"] - entry) / entry) * 100
        loss_amount = ((entry - stop) / entry) * 100

        ev = (win_pct * win_amount) - (loss_pct * loss_amount)
        results["expected_value"] = round(ev, 2)
        results["ev_detail"] = (
            f"Expected value: {ev:+.2f}% per trade. "
            f"{'Positive EV — this trade has a statistical edge.' if ev > 0 else 'Negative EV — the odds are against this trade.'}"
        )
    else:
        results["expected_value"] = 0
        results["ev_detail"] = "Cannot calculate EV without targets."

    # Price distribution at end of period
    final_prices = paths[:, -1]
    results["price_distribution"] = {
        "p10": round(float(np.percentile(final_prices, 10)), 2),
        "p25": round(float(np.percentile(final_prices, 25)), 2),
        "p50": round(float(np.percentile(final_prices, 50)), 2),
        "p75": round(float(np.percentile(final_prices, 75)), 2),
        "p90": round(float(np.percentile(final_prices, 90)), 2),
        "mean": round(float(np.mean(final_prices)), 2),
    }

    # Win/Loss/Neutral breakdown
    wins = np.sum(final_prices > entry)
    losses = np.sum(final_prices < stop)
    neutral = n_simulations - wins - losses
    results["outcome_distribution"] = {
        "profitable": round(wins / n_simulations * 100, 1),
        "stopped_out": round(losses / n_simulations * 100, 1),
        "neutral": round(neutral / n_simulations * 100, 1),
    }

    return results


if __name__ == "__main__":
    from data.fetcher import fetch_single
    from signals.confluence import apply_all_indicators

    print("=" * 60)
    print("  SwingEdge — Monte Carlo Simulation Test")
    print("=" * 60)

    for ticker in ["JNJ", "AAPL", "FAST"]:
        print(f"\n{'─' * 60}")
        print(f"  {ticker}")
        df = fetch_single(ticker, period="6mo")
        df = apply_all_indicators(df)

        price = float(df["Close"].iloc[-1])
        atr = float(df["ATR"].iloc[-1]) if "ATR" in df.columns else price * 0.02
        entry = price
        stop = price - (atr * 1.5)
        targets = [
            {"price": round(price + atr * 2.5, 2)},
            {"price": round(price + atr * 4, 2)},
            {"price": round(price + atr * 5.5, 2)},
        ]

        mc = run_monte_carlo(df, entry, stop, targets, days=20, n_simulations=5000)

        print(f"  Price: ${price:.2f} | Stop: ${stop:.2f}")
        print(f"  Volatility: {mc['volatility']}%/day | Mean return: {mc['mean_return']}%/day")
        print(f"\n  Stop Loss Probability: {mc['prob_stop_loss']}%")
        print(f"\n  Target Probabilities:")
        for t in mc["targets"]:
            print(f"    T{t['tier']}: ${t['price']} — {t['probability']}% chance "
                  f"(avg {t['avg_days']} days, best {t['best_case_days']} days)")

        print(f"\n  Expected Value: {mc['expected_value']:+.2f}%")
        print(f"  {mc['ev_detail']}")

        dist = mc["price_distribution"]
        print(f"\n  Price Distribution (20 days):")
        print(f"    10th: ${dist['p10']} | 25th: ${dist['p25']} | "
              f"50th: ${dist['p50']} | 75th: ${dist['p75']} | 90th: ${dist['p90']}")

        out = mc["outcome_distribution"]
        print(f"\n  Outcomes: {out['profitable']}% profitable | "
              f"{out['stopped_out']}% stopped | {out['neutral']}% neutral")