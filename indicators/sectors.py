"""
SwingEdge — Sector Rotation Analysis
Identifies which sectors money is flowing into/out of.
"""

import pandas as pd
import numpy as np
import sys, os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from data.fetcher import fetch_single


# Sector ETFs and their constituent stocks
SECTOR_MAP = {
    "Technology": {
        "etf": "XLK",
        "stocks": ["AAPL", "MSFT", "NVDA", "AVGO", "CRM", "ORCL", "ADBE", "AMD", "QCOM", "INTC", "TXN", "CSCO"],
    },
    "Healthcare": {
        "etf": "XLV",
        "stocks": ["UNH", "JNJ", "LLY", "ABBV", "MRK", "PFE", "TMO", "ABT", "AMGN", "GILD", "VRTX", "ISRG"],
    },
    "Financials": {
        "etf": "XLF",
        "stocks": ["JPM", "V", "MA", "BAC", "GS", "BLK", "SPGI", "CB", "MMC", "PNC", "USB"],
    },
    "Consumer Staples": {
        "etf": "XLP",
        "stocks": ["PG", "KO", "PEP", "COST", "WMT", "MCD", "MDLZ", "CL", "MO", "WBA"],
    },
    "Energy": {
        "etf": "XLE",
        "stocks": ["XOM", "CVX", "SLB", "EOG"],
    },
    "Industrials": {
        "etf": "XLI",
        "stocks": ["CAT", "DE", "BA", "HON", "UNP", "RTX", "NOC", "GE"],
    },
    "Consumer Discretionary": {
        "etf": "XLY",
        "stocks": ["AMZN", "TSLA", "HD", "NKE", "LOW", "TGT", "BKNG"],
    },
    "Utilities": {
        "etf": "XLU",
        "stocks": ["NEE", "DUK", "SO"],
    },
    "Materials": {
        "etf": "XLB",
        "stocks": ["LIN", "APD", "SHW"],
    },
    "Real Estate": {
        "etf": "XLRE",
        "stocks": ["PLD"],
    },
    "Communication": {
        "etf": "XLC",
        "stocks": ["GOOGL", "META"],
    },
}


def get_sector_for_ticker(ticker: str) -> str:
    """Find which sector a ticker belongs to."""
    clean = ticker.replace(".AX", "")
    for sector, data in SECTOR_MAP.items():
        if clean in data["stocks"]:
            return sector
    return "Unknown"


def analyze_sector_rotation(period: str = "1mo") -> dict:
    """
    Analyze which sectors are gaining/losing momentum.
    Compares sector ETF performance over the period.
    
    Returns:
        Dict with sector rankings and rotation signal.
    """
    results = []

    for sector, data in SECTOR_MAP.items():
        etf = data["etf"]
        try:
            df = fetch_single(etf, period="3mo")
            if df.empty or len(df) < 20:
                continue

            # Performance over different periods
            ret_1w = float((df["Close"].iloc[-1] / df["Close"].iloc[-5] - 1) * 100) if len(df) >= 5 else 0
            ret_1m = float((df["Close"].iloc[-1] / df["Close"].iloc[-21] - 1) * 100) if len(df) >= 21 else 0
            ret_3m = float((df["Close"].iloc[-1] / df["Close"].iloc[0] - 1) * 100)

            # Volume trend
            vol_recent = df["Volume"].tail(5).mean()
            vol_avg = df["Volume"].tail(20).mean()
            vol_ratio = float(vol_recent / vol_avg) if vol_avg > 0 else 1

            # Momentum score (weighted recent > older)
            momentum = ret_1w * 0.5 + ret_1m * 0.3 + ret_3m * 0.2

            results.append({
                "sector": sector,
                "etf": etf,
                "ret_1w": round(ret_1w, 2),
                "ret_1m": round(ret_1m, 2),
                "ret_3m": round(ret_3m, 2),
                "vol_ratio": round(vol_ratio, 2),
                "momentum": round(momentum, 2),
            })

        except Exception as e:
            print(f"  [WARN] Sector {sector} ({etf}) failed: {e}")

    # Rank by momentum
    results.sort(key=lambda x: x["momentum"], reverse=True)

    # Determine rotation phase
    if results:
        top_sectors = [r["sector"] for r in results[:3]]
        bottom_sectors = [r["sector"] for r in results[-3:]]

        # Classic rotation signals
        if "Utilities" in top_sectors or "Consumer Staples" in top_sectors:
            phase = "DEFENSIVE"
            detail = "Money rotating into defensive sectors — late cycle or risk-off environment."
        elif "Technology" in top_sectors and "Consumer Discretionary" in top_sectors:
            phase = "RISK_ON"
            detail = "Money flowing into growth/tech — risk-on environment favors aggressive swing trades."
        elif "Energy" in top_sectors or "Materials" in top_sectors:
            phase = "INFLATIONARY"
            detail = "Commodity sectors leading — inflationary rotation. Favor real asset stocks."
        elif "Financials" in top_sectors:
            phase = "EARLY_CYCLE"
            detail = "Financials leading — typical early cycle rotation. Broad market may be recovering."
        else:
            phase = "MIXED"
            detail = "No clear rotation signal — be selective with entries."
    else:
        phase = "UNKNOWN"
        detail = "Unable to determine sector rotation."
        top_sectors = []
        bottom_sectors = []

    return {
        "rankings": results,
        "phase": phase,
        "detail": detail,
        "top_sectors": top_sectors,
        "bottom_sectors": bottom_sectors,
    }


def get_sector_bias(ticker: str, rotation_data: dict = None) -> dict:
    """
    Get sector-specific bias for a ticker.
    Returns bonus/penalty based on whether the stock's sector is in favor.
    """
    sector = get_sector_for_ticker(ticker)

    if rotation_data is None:
        rotation_data = analyze_sector_rotation()

    top = rotation_data.get("top_sectors", [])
    bottom = rotation_data.get("bottom_sectors", [])

    if sector in top:
        return {
            "sector": sector,
            "bias": "FAVORABLE",
            "score_adjustment": 0.15,
            "detail": f"{sector} sector is in the top 3 right now — money is flowing in.",
        }
    elif sector in bottom:
        return {
            "sector": sector,
            "bias": "UNFAVORABLE",
            "score_adjustment": -0.10,
            "detail": f"{sector} sector is underperforming — headwind for this stock.",
        }
    else:
        return {
            "sector": sector,
            "bias": "NEUTRAL",
            "score_adjustment": 0,
            "detail": f"{sector} sector is performing in-line with the market.",
        }


if __name__ == "__main__":
    print("=" * 60)
    print("  SwingEdge — Sector Rotation Test")
    print("=" * 60)

    rotation = analyze_sector_rotation()

    print(f"\n  Rotation Phase: {rotation['phase']}")
    print(f"  {rotation['detail']}")

    print(f"\n  Sector Rankings (by momentum):")
    for i, r in enumerate(rotation["rankings"], 1):
        emoji = "🟢" if r["momentum"] > 0 else "🔴"
        print(f"    {i:2d}. {emoji} {r['sector']:25s} {r['momentum']:+6.2f}% | "
              f"1w: {r['ret_1w']:+.1f}% | 1m: {r['ret_1m']:+.1f}% | "
              f"3m: {r['ret_3m']:+.1f}%")

    print(f"\n  Top: {rotation['top_sectors']}")
    print(f"  Bottom: {rotation['bottom_sectors']}")

    # Test sector bias
    print(f"\n  Sector Bias Tests:")
    for t in ["AAPL", "JNJ", "XOM", "JPM"]:
        bias = get_sector_bias(t, rotation)
        print(f"    {t}: {bias['sector']} — {bias['bias']} ({bias['detail']})")