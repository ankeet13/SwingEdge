"""
SwingEdge — Earnings Calendar Awareness
Flags stocks with upcoming earnings to prevent swing trading through events.
"""

import yfinance as yf
import pandas as pd
from datetime import datetime, timedelta
import sys, os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from data.cache import DataCache

earnings_cache = DataCache(default_ttl=3600)  # 1 hour cache


def check_earnings(ticker: str) -> dict:
    """
    Check if a stock has upcoming earnings within the next 14 days.
    
    Returns:
        Dict with earnings date, days until, and risk assessment.
    """
    cache_key = f"earnings_{ticker}"
    cached = earnings_cache.get(cache_key)
    if cached is not None:
        return cached

    try:
        stock = yf.Ticker(ticker)
        cal = stock.calendar

        if cal is None or (isinstance(cal, pd.DataFrame) and cal.empty):
            result = {
                "has_upcoming": False,
                "date": None,
                "days_until": None,
                "risk": "CLEAR",
                "detail": "No upcoming earnings detected.",
            }
            earnings_cache.set(cache_key, result)
            return result

        # Extract earnings date
        earnings_date = None
        if isinstance(cal, dict):
            ed = cal.get("Earnings Date", None)
            if ed is not None:
                if isinstance(ed, list) and len(ed) > 0:
                    earnings_date = pd.Timestamp(ed[0])
                elif isinstance(ed, (pd.Timestamp, datetime)):
                    earnings_date = pd.Timestamp(ed)
        elif isinstance(cal, pd.DataFrame):
            if "Earnings Date" in cal.columns:
                vals = cal["Earnings Date"].dropna()
                if len(vals) > 0:
                    earnings_date = pd.Timestamp(vals.iloc[0])
            elif "Earnings Date" in cal.index:
                val = cal.loc["Earnings Date"]
                if isinstance(val, pd.Series) and len(val) > 0:
                    earnings_date = pd.Timestamp(val.iloc[0])

        if earnings_date is None:
            result = {
                "has_upcoming": False,
                "date": None,
                "days_until": None,
                "risk": "CLEAR",
                "detail": "No upcoming earnings detected.",
            }
            earnings_cache.set(cache_key, result)
            return result

        # Make timezone naive for comparison
        if earnings_date.tzinfo is not None:
            earnings_date = earnings_date.tz_localize(None)

        now = pd.Timestamp.now()
        days_until = (earnings_date - now).days

        if days_until < 0:
            risk = "CLEAR"
            detail = f"Last earnings was {abs(days_until)} days ago. Clear to trade."
        elif days_until <= 3:
            risk = "DANGER"
            detail = f"EARNINGS IN {days_until} DAYS ({earnings_date.strftime('%b %d')}). Do NOT swing trade — gap risk is extreme."
        elif days_until <= 7:
            risk = "HIGH"
            detail = f"Earnings in {days_until} days ({earnings_date.strftime('%b %d')}). Very risky for swing trades — consider waiting."
        elif days_until <= 14:
            risk = "MODERATE"
            detail = f"Earnings in {days_until} days ({earnings_date.strftime('%b %d')}). Be cautious — exit before earnings or reduce size."
        else:
            risk = "CLEAR"
            detail = f"Next earnings: {earnings_date.strftime('%b %d')} ({days_until} days away). Safe window for swing trades."

        result = {
            "has_upcoming": days_until >= 0 and days_until <= 14,
            "date": earnings_date.strftime("%Y-%m-%d"),
            "days_until": max(0, days_until),
            "risk": risk,
            "detail": detail,
        }
        earnings_cache.set(cache_key, result)
        return result

    except Exception as e:
        result = {
            "has_upcoming": False,
            "date": None,
            "days_until": None,
            "risk": "UNKNOWN",
            "detail": f"Could not check earnings: {str(e)[:50]}",
        }
        earnings_cache.set(cache_key, result)
        return result


if __name__ == "__main__":
    print("=" * 60)
    print("  SwingEdge — Earnings Calendar Test")
    print("=" * 60)

    for ticker in ["AAPL", "JNJ", "FAST", "NVDA", "TSLA", "BHP.AX"]:
        result = check_earnings(ticker)
        emoji = "🔴" if result["risk"] == "DANGER" else "🟡" if result["risk"] in ("HIGH", "MODERATE") else "🟢"
        print(f"\n  {emoji} {ticker}:")
        print(f"    Risk: {result['risk']}")
        print(f"    {result['detail']}")