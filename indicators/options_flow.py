"""
SwingEdge — Options Flow Analysis
Analyzes put/call ratios and unusual options activity.
"""

import yfinance as yf
import pandas as pd
import numpy as np
import sys, os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from data.cache import DataCache

options_cache = DataCache(default_ttl=600)  # 10 min cache


def analyze_options_flow(ticker: str) -> dict:
    """
    Analyze options activity for bullish/bearish signals.
    
    Looks at:
      - Put/Call ratio (low = bullish, high = bearish)
      - Unusual volume on calls vs puts
      - Near-term vs far-term activity
    """
    cache_key = f"options_{ticker}"
    cached = options_cache.get(cache_key)
    if cached is not None:
        return cached

    try:
        stock = yf.Ticker(ticker)
        expirations = stock.options

        if not expirations or len(expirations) == 0:
            result = _no_data()
            options_cache.set(cache_key, result)
            return result

        # Analyze nearest 2 expirations
        total_call_vol = 0
        total_put_vol = 0
        total_call_oi = 0
        total_put_oi = 0
        near_call_vol = 0
        near_put_vol = 0

        for i, exp in enumerate(expirations[:3]):
            try:
                chain = stock.option_chain(exp)
                calls = chain.calls
                puts = chain.puts

                cv = int(calls["volume"].sum()) if "volume" in calls.columns else 0
                pv = int(puts["volume"].sum()) if "volume" in puts.columns else 0
                coi = int(calls["openInterest"].sum()) if "openInterest" in calls.columns else 0
                poi = int(puts["openInterest"].sum()) if "openInterest" in puts.columns else 0

                total_call_vol += cv
                total_put_vol += pv
                total_call_oi += coi
                total_put_oi += poi

                if i == 0:
                    near_call_vol = cv
                    near_put_vol = pv

            except:
                continue

        if total_call_vol + total_put_vol == 0:
            result = _no_data()
            options_cache.set(cache_key, result)
            return result

        # Put/Call Ratio
        pc_ratio_vol = total_put_vol / max(total_call_vol, 1)
        pc_ratio_oi = total_put_oi / max(total_call_oi, 1)

        # Near-term skew (short-dated options = more speculative)
        near_pc = near_put_vol / max(near_call_vol, 1) if near_call_vol + near_put_vol > 0 else 1.0

        # Signal interpretation
        if pc_ratio_vol < 0.5:
            signal = 0.7
            sentiment = "VERY_BULLISH"
            detail = f"Put/call ratio {pc_ratio_vol:.2f} — heavy call buying indicates strong bullish sentiment."
        elif pc_ratio_vol < 0.7:
            signal = 0.4
            sentiment = "BULLISH"
            detail = f"Put/call ratio {pc_ratio_vol:.2f} — more calls than puts, moderately bullish."
        elif pc_ratio_vol < 1.0:
            signal = 0.0
            sentiment = "NEUTRAL"
            detail = f"Put/call ratio {pc_ratio_vol:.2f} — balanced options activity."
        elif pc_ratio_vol < 1.5:
            signal = -0.3
            sentiment = "BEARISH"
            detail = f"Put/call ratio {pc_ratio_vol:.2f} — more puts than calls, hedging or bearish bets."
        else:
            signal = -0.6
            sentiment = "VERY_BEARISH"
            detail = f"Put/call ratio {pc_ratio_vol:.2f} — heavy put buying, significant bearish sentiment."

        # Check for unusual activity
        unusual = False
        if total_call_vol > total_call_oi * 0.5:
            unusual = True
            detail += " Unusual call volume detected — possible institutional buying."
            signal += 0.2
        elif total_put_vol > total_put_oi * 0.5:
            unusual = True
            detail += " Unusual put volume detected — possible institutional hedging."
            signal -= 0.2

        signal = max(-1.0, min(1.0, signal))

        result = {
            "signal": round(signal, 2),
            "sentiment": sentiment,
            "pc_ratio_vol": round(pc_ratio_vol, 2),
            "pc_ratio_oi": round(pc_ratio_oi, 2),
            "total_call_vol": total_call_vol,
            "total_put_vol": total_put_vol,
            "unusual_activity": unusual,
            "detail": detail,
        }
        options_cache.set(cache_key, result)
        return result

    except Exception as e:
        result = _no_data(str(e))
        options_cache.set(cache_key, result)
        return result


def _no_data(err=""):
    return {
        "signal": 0,
        "sentiment": "N/A",
        "pc_ratio_vol": 0,
        "pc_ratio_oi": 0,
        "total_call_vol": 0,
        "total_put_vol": 0,
        "unusual_activity": False,
        "detail": f"No options data available.{' ' + err if err else ''}",
    }


if __name__ == "__main__":
    print("=" * 60)
    print("  SwingEdge — Options Flow Test")
    print("=" * 60)

    for ticker in ["AAPL", "JNJ", "FAST", "NVDA", "TSLA"]:
        result = analyze_options_flow(ticker)
        emoji = "🟢" if result["signal"] > 0.3 else "🔴" if result["signal"] < -0.3 else "⚪"
        print(f"\n  {emoji} {ticker}:")
        print(f"    Sentiment: {result['sentiment']}")
        print(f"    P/C Ratio: {result['pc_ratio_vol']}")
        print(f"    Call Vol:  {result['total_call_vol']:,}")
        print(f"    Put Vol:   {result['total_put_vol']:,}")
        print(f"    Unusual:   {result['unusual_activity']}")
        print(f"    {result['detail']}")