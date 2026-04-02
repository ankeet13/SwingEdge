"""
SwingEdge — Entry & Exit Calculator
Calculates exact entry price, stop-loss, tiered profit targets, and timelines.
"""

import pandas as pd
import numpy as np
import sys, os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config.settings import (
    ATR_MULTIPLIER_STOP, ATR_MULTIPLIER_TARGET,
    RISK_REWARD_RATIO, MAX_RISK_PER_TRADE,
    DEFAULT_ACCOUNT_SIZE, FIB_EXTENSION,
)


def calculate_entry_exit(df: pd.DataFrame, confluence_result: dict) -> dict:
    if df.empty or len(df) < 20:
        return {"error": "Insufficient data"}

    latest = df.iloc[-1]
    verdict = confluence_result.get("verdict", "NEUTRAL")
    indicators = confluence_result.get("indicators", {})

    current_price = round(float(latest["Close"]), 2)
    atr = float(latest.get("ATR", current_price * 0.02))
    if pd.isna(atr) or atr == 0:
        atr = current_price * 0.02

    entry = _calculate_entry(current_price, latest, verdict, atr)
    stop_loss = _calculate_stop(entry, latest, indicators, atr)
    targets = _calculate_targets(entry, stop_loss, latest, indicators, atr)

    risk_per_share = round(abs(entry - stop_loss), 2)
    risk_pct = round((risk_per_share / entry) * 100, 2) if entry > 0 else 0

    target_metrics = []
    for i, target in enumerate(targets):
        reward = round(abs(target["price"] - entry), 2)
        rr_ratio = round(reward / risk_per_share, 2) if risk_per_share > 0 else 0
        upside_pct = round(((target["price"] - entry) / entry) * 100, 2)
        target_metrics.append({
            "tier": i + 1,
            "price": target["price"],
            "method": target["method"],
            "reward_per_share": reward,
            "rr_ratio": rr_ratio,
            "upside_pct": upside_pct,
        })

    sizing = calculate_position_size(entry, stop_loss)

    # Timeline estimation
    targets_with_time = estimate_timeline(df, entry, [
        {"price": t["price"], "method": t["method"]} for t in targets
    ])
    for i, tm in enumerate(target_metrics):
        if i < len(targets_with_time):
            tm["est_days"] = targets_with_time[i].get("est_days", 10)
            tm["timeline"] = targets_with_time[i].get("timeline", "~10 days")

    # Buy zone
    buy_zone_low = round(entry - (atr * 0.3), 2)
    buy_zone_high = round(entry + (atr * 0.15), 2)

    return {
        "entry": entry,
        "stop_loss": stop_loss,
        "risk_per_share": risk_per_share,
        "risk_pct": risk_pct,
        "targets": target_metrics,
        "position_sizing": sizing,
        "atr": round(atr, 2),
        "verdict": verdict,
        "buy_zone": {"low": buy_zone_low, "high": buy_zone_high},
    }


def estimate_timeline(df: pd.DataFrame, entry: float, targets: list) -> list:
    """
    Estimate trading days to reach each target
    based on ATR and recent momentum.
    """
    if df.empty or len(df) < 20:
        return targets

    atr = df["ATR"].iloc[-1] if "ATR" in df.columns else abs(df["Close"].diff()).mean()
    if pd.isna(atr) or atr == 0:
        atr = abs(df["Close"].diff()).mean()

    avg_daily_move = float(atr) * 0.4

    recent_returns = df["Close"].pct_change(5).iloc[-1]
    if not pd.isna(recent_returns) and recent_returns > 0:
        momentum_boost = 1.2
    else:
        momentum_boost = 0.8

    adjusted_move = avg_daily_move * momentum_boost

    for target in targets:
        distance = abs(target["price"] - entry)
        if adjusted_move > 0:
            est_days = round(distance / adjusted_move)
            est_days = max(2, min(est_days, 60))
        else:
            est_days = 10

        target["est_days"] = est_days

        if est_days <= 5:
            target["timeline"] = f"{est_days} days (short swing)"
        elif est_days <= 15:
            target["timeline"] = f"{est_days} days (standard swing)"
        elif est_days <= 30:
            target["timeline"] = f"{est_days} days (extended swing)"
        else:
            target["timeline"] = f"{est_days} days (position trade)"

    return targets


def _calculate_entry(price, latest, verdict, atr):
    if verdict in ("STRONG_BUY", "BUY"):
        pullback_entry = price - (atr * 0.3)
        ema20 = latest.get("EMA_20", price)
        if not pd.isna(ema20):
            entry = max(pullback_entry, float(ema20) * 0.995)
        else:
            entry = pullback_entry
        return round(entry, 2)
    elif verdict in ("LEAN_BULLISH",):
        return round(price, 2)
    else:
        return round(price, 2)


def _calculate_stop(entry, latest, indicators, atr):
    stops = []

    atr_stop = entry - (atr * ATR_MULTIPLIER_STOP)
    stops.append(atr_stop)

    levels_data = indicators.get("levels", {})
    support_levels = levels_data.get("support_levels", [])
    if support_levels:
        nearest_support = support_levels[0]["price"]
        support_stop = float(nearest_support) * 0.995
        stops.append(support_stop)

    swing_low = levels_data.get("swing_low", 0)
    if swing_low > 0:
        swing_stop = float(swing_low) * 0.995
        stops.append(swing_stop)

    bb_lower = latest.get("BB_Lower", 0)
    if not pd.isna(bb_lower) and bb_lower > 0:
        bb_stop = float(bb_lower) * 0.99
        stops.append(bb_stop)

    valid_stops = [s for s in stops if s < entry]
    if valid_stops:
        best_stop = max(valid_stops)
        min_stop = entry * 0.99
        if best_stop > min_stop:
            best_stop = min(valid_stops)
        return round(best_stop, 2)

    return round(atr_stop, 2)


def _calculate_targets(entry, stop, latest, indicators, atr):
    risk = abs(entry - stop)
    targets = []

    levels_data = indicators.get("levels", {})
    resistance_levels = levels_data.get("resistance_levels", [])
    fib_extensions = levels_data.get("fib_extension", {})

    t1_candidates = []
    t1_candidates.append(entry + (atr * ATR_MULTIPLIER_TARGET))
    if resistance_levels:
        t1_candidates.append(float(resistance_levels[0]["price"]))
    t1_candidates.append(entry + (risk * 2.0))
    valid_t1 = [t for t in t1_candidates if t > entry]
    t1 = min(valid_t1) if valid_t1 else entry + (risk * 2)
    targets.append({"price": round(t1, 2), "method": "Conservative (nearest target)"})

    t2_candidates = []
    fib_127 = fib_extensions.get("127%", 0)
    if fib_127 and float(fib_127) > entry:
        t2_candidates.append(float(fib_127))
    t2_candidates.append(entry + (risk * RISK_REWARD_RATIO))
    if len(resistance_levels) > 1:
        t2_candidates.append(float(resistance_levels[1]["price"]))
    valid_t2 = [t for t in t2_candidates if t > t1]
    t2 = max(valid_t2) if valid_t2 else t1 * 1.02
    targets.append({"price": round(t2, 2), "method": "Base case (Fib/R:R target)"})

    t3_candidates = []
    fib_161 = fib_extensions.get("161%", 0)
    if fib_161 and float(fib_161) > entry:
        t3_candidates.append(float(fib_161))
    t3_candidates.append(entry + (risk * 3.5))
    bb_upper = latest.get("BB_Upper", 0)
    if not pd.isna(bb_upper) and float(bb_upper) > t2:
        t3_candidates.append(float(bb_upper))
    valid_t3 = [t for t in t3_candidates if t > t2]
    t3 = max(valid_t3) if valid_t3 else t2 * 1.03
    targets.append({"price": round(t3, 2), "method": "Stretch (Fib extension/momentum)"})

    return targets


def calculate_position_size(entry, stop, account_size=DEFAULT_ACCOUNT_SIZE, risk_pct=MAX_RISK_PER_TRADE):
    risk_per_share = abs(entry - stop)
    if risk_per_share == 0:
        return {"shares": 0, "dollar_risk": 0, "position_value": 0, "pct_of_account": 0}

    dollar_risk = account_size * risk_pct
    shares = int(dollar_risk / risk_per_share)
    position_value = round(shares * entry, 2)
    pct_of_account = round((position_value / account_size) * 100, 1)

    return {
        "shares": shares,
        "dollar_risk": round(dollar_risk, 2),
        "risk_per_share": round(risk_per_share, 2),
        "position_value": position_value,
        "pct_of_account": pct_of_account,
        "account_size": account_size,
    }


if __name__ == "__main__":
    from data.fetcher import fetch_single
    from signals.confluence import apply_all_indicators, score_setup

    print("=" * 60)
    print("  SwingEdge — Entry/Exit Calculator Test")
    print("=" * 60)

    for ticker in ["BHP.AX", "NVDA"]:
        print(f"\n{'─' * 60}")
        print(f"  {ticker}")
        print(f"{'─' * 60}")

        df = fetch_single(ticker)
        if df.empty:
            continue

        df = apply_all_indicators(df)
        confluence = score_setup(df)
        trade = calculate_entry_exit(df, confluence)

        if "error" in trade:
            print(f"  {trade['error']}")
            continue

        print(f"\n  Verdict:     {trade['verdict']}")
        print(f"  Entry:       ${trade['entry']}")
        print(f"  Buy Zone:    ${trade['buy_zone']['low']} — ${trade['buy_zone']['high']}")
        print(f"  Stop-Loss:   ${trade['stop_loss']}")
        print(f"  Risk/Share:  ${trade['risk_per_share']} ({trade['risk_pct']}%)")

        print(f"\n  Profit Targets:")
        for t in trade["targets"]:
            print(f"    T{t['tier']}: ${t['price']:>10} | "
                  f"+{t['upside_pct']}% | "
                  f"R:R {t['rr_ratio']}:1 | "
                  f"{t.get('timeline', '?')} | "
                  f"{t['method']}")

        sizing = trade["position_sizing"]
        print(f"\n  Position Sizing (${sizing['account_size']:,} account):")
        print(f"    Shares:     {sizing['shares']}")
        print(f"    Risk:       ${sizing['dollar_risk']}")
        print(f"    Position:   ${sizing['position_value']:,.2f} ({sizing['pct_of_account']}% of account)")