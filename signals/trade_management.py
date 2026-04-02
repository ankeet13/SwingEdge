"""
SwingEdge — Trade Management Rules
Dynamic stop adjustment, scaling, and exit logic.
"""

import pandas as pd
import numpy as np
import sys, os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def calculate_trailing_stops(entry: float, current_price: float,
                               atr: float, targets: list) -> dict:
    """
    Calculate dynamic trailing stop levels based on where price is
    relative to entry and targets.
    
    The stop tightens as price moves in your favor.
    """
    if current_price <= entry:
        # Price hasn't moved yet or is underwater
        return {
            "action": "HOLD_INITIAL_STOP",
            "detail": "Price at or below entry — maintain original stop loss.",
            "trailing_stop": None,
        }

    gain_pct = ((current_price - entry) / entry) * 100

    # Break-even stop: once price moves 1x ATR in your favor
    if gain_pct >= (atr / entry * 100):
        breakeven_stop = round(entry + (atr * 0.1), 2)  # Slightly above entry

        # If T1 reached, tighten to below T1
        if targets and len(targets) > 0:
            t1 = targets[0].get("price", 0)
            if current_price >= t1 and t1 > 0:
                # T1 reached: move stop to entry + 50% of (T1 - entry)
                t1_stop = round(entry + (t1 - entry) * 0.5, 2)

                if targets and len(targets) > 1:
                    t2 = targets[1].get("price", 0)
                    if current_price >= t2 and t2 > 0:
                        # T2 reached: move stop to T1
                        return {
                            "action": "TRAIL_TO_T1",
                            "trailing_stop": round(t1, 2),
                            "detail": f"T2 reached! Trail stop to T1 (${t1}). Let remaining position ride to T3.",
                            "scale_out": "Take 40% profit at T2. Hold 20% for T3.",
                        }

                return {
                    "action": "TRAIL_ABOVE_ENTRY",
                    "trailing_stop": t1_stop,
                    "detail": f"T1 reached! Move stop to ${t1_stop} (above entry). Take 40% profit.",
                    "scale_out": "Sell 40% of position at T1. Hold rest for T2/T3.",
                }

        return {
            "action": "MOVE_TO_BREAKEVEN",
            "trailing_stop": breakeven_stop,
            "detail": f"Price moved 1x ATR in your favor. Move stop to breakeven (${breakeven_stop}).",
            "scale_out": None,
        }

    return {
        "action": "HOLD_INITIAL_STOP",
        "detail": "Price moving favorably but not yet enough to trail. Maintain original stop.",
        "trailing_stop": None,
    }


def generate_trade_plan(trade: dict, confluence: dict) -> dict:
    """
    Generate a complete trade management plan with rules for every scenario.
    """
    entry = trade.get("entry", 0)
    stop = trade.get("stop_loss", 0)
    targets = trade.get("targets", [])
    atr = trade.get("atr", 0)
    verdict = trade.get("verdict", "NEUTRAL")

    plan = {
        "entry_rules": [],
        "management_rules": [],
        "exit_rules": [],
        "risk_rules": [],
    }

    # ── Entry Rules ──
    buy_zone = trade.get("buy_zone", {})
    if buy_zone:
        plan["entry_rules"].append(
            f"Enter between ${buy_zone.get('low', 0)} — ${buy_zone.get('high', 0)}. "
            f"Use a limit order, don't chase with a market order."
        )

    if verdict in ("STRONG_BUY", "BUY"):
        plan["entry_rules"].append(
            "Enter 100% of planned position size at the buy zone."
        )
    elif verdict == "LEAN_BULLISH":
        plan["entry_rules"].append(
            "Enter only 50% of planned position. Add the other 50% if price confirms "
            "with a close above the buy zone on volume."
        )

    plan["entry_rules"].append(
        f"Set stop loss at ${stop} IMMEDIATELY after entry. Do not move it lower."
    )

    # ── Management Rules ──
    if atr > 0:
        plan["management_rules"].append(
            f"Once price moves ${round(atr, 2)} above entry, move stop to breakeven (${round(entry + atr * 0.1, 2)})."
        )

    if targets and len(targets) >= 1:
        t1 = targets[0]
        plan["management_rules"].append(
            f"At T1 (${t1['price']}): sell 40% of position and move stop above entry."
        )
    if targets and len(targets) >= 2:
        t2 = targets[1]
        plan["management_rules"].append(
            f"At T2 (${t2['price']}): sell another 40% and trail stop to T1."
        )
    if targets and len(targets) >= 3:
        t3 = targets[2]
        plan["management_rules"].append(
            f"At T3 (${t3['price']}): sell final 20%. Trade complete."
        )

    # ── Exit Rules ──
    plan["exit_rules"].append(
        f"EXIT immediately if price closes below ${stop}. No exceptions."
    )
    plan["exit_rules"].append(
        "EXIT if a bearish engulfing or evening star pattern forms on high volume after T1."
    )
    plan["exit_rules"].append(
        "EXIT if MACD crosses bearish while price is between entry and T1."
    )
    plan["exit_rules"].append(
        f"TIME EXIT: If T1 not reached within {targets[0].get('est_days', 10) * 2 if targets else 20} trading days, "
        f"reassess. Close if conditions have deteriorated."
    )

    # ── Risk Rules ──
    plan["risk_rules"].append(
        "Never risk more than 2% of account on this trade."
    )
    plan["risk_rules"].append(
        "Never move your stop loss further from entry (only closer)."
    )
    plan["risk_rules"].append(
        "If you lose 3 trades in a row, reduce position size by 50% for the next 2 trades."
    )
    plan["risk_rules"].append(
        "Don't add to a losing position. Average down = average disaster."
    )

    return plan


if __name__ == "__main__":
    print("=" * 60)
    print("  SwingEdge — Trade Management Test")
    print("=" * 60)

    # Simulate scenarios
    trade = {
        "entry": 244.0,
        "stop_loss": 238.0,
        "atr": 4.0,
        "buy_zone": {"low": 243.0, "high": 245.0},
        "verdict": "BUY",
        "targets": [
            {"price": 250.0, "tier": 1, "est_days": 5},
            {"price": 258.0, "tier": 2, "est_days": 10},
            {"price": 265.0, "tier": 3, "est_days": 15},
        ],
    }

    print("\n  Trade Plan:")
    plan = generate_trade_plan(trade, {})
    for section, rules in plan.items():
        print(f"\n  {section.upper().replace('_', ' ')}:")
        for rule in rules:
            print(f"    • {rule}")

    print(f"\n  Trailing Stop Scenarios:")
    for price in [243, 244, 248, 250, 255, 258, 262]:
        result = calculate_trailing_stops(244, price, 4.0, trade["targets"])
        print(f"    Price ${price}: {result['action']} — {result['detail']}")