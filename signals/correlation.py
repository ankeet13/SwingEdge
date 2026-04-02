"""
SwingEdge — Correlation Analysis
Checks correlation between stocks to prevent hidden concentration risk.
"""

import pandas as pd
import numpy as np
import sys, os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from data.fetcher import fetch_single
from data.cache import DataCache

corr_cache = DataCache(default_ttl=600)


def calculate_correlation(ticker1: str, ticker2: str, period: str = "3mo") -> float:
    """Calculate price correlation between two stocks."""
    cache_key = f"corr_{min(ticker1,ticker2)}_{max(ticker1,ticker2)}"
    cached = corr_cache.get(cache_key)
    if cached is not None:
        return cached

    try:
        df1 = fetch_single(ticker1, period=period)
        df2 = fetch_single(ticker2, period=period)

        if df1.empty or df2.empty:
            return 0.0

        common = df1.index.intersection(df2.index)
        if len(common) < 20:
            return 0.0

        ret1 = df1.loc[common, "Close"].pct_change().dropna()
        ret2 = df2.loc[common, "Close"].pct_change().dropna()

        common_ret = ret1.index.intersection(ret2.index)
        if len(common_ret) < 20:
            return 0.0

        corr = float(ret1.loc[common_ret].corr(ret2.loc[common_ret]))
        corr_cache.set(cache_key, corr)
        return round(corr, 3)

    except:
        return 0.0


def check_portfolio_correlation(new_ticker: str, existing_tickers: list) -> dict:
    """
    Check how correlated a new stock is with existing portfolio positions.
    
    Returns:
        Dict with correlation scores and warnings.
    """
    if not existing_tickers:
        return {
            "max_correlation": 0,
            "avg_correlation": 0,
            "correlations": {},
            "risk": "CLEAR",
            "detail": "No existing positions — no correlation risk.",
        }

    correlations = {}
    for existing in existing_tickers:
        if existing == new_ticker:
            continue
        corr = calculate_correlation(new_ticker, existing)
        correlations[existing] = corr

    if not correlations:
        return {
            "max_correlation": 0,
            "avg_correlation": 0,
            "correlations": {},
            "risk": "CLEAR",
            "detail": "No correlation data available.",
        }

    max_corr = max(correlations.values())
    avg_corr = np.mean(list(correlations.values()))
    high_corr_pairs = {k: v for k, v in correlations.items() if abs(v) > 0.7}

    if max_corr > 0.85:
        risk = "HIGH"
        worst = max(correlations, key=correlations.get)
        detail = (f"Very high correlation ({max_corr:.2f}) with {worst}. "
                  f"These stocks move together — you're essentially doubling your bet. "
                  f"Consider replacing one.")
    elif max_corr > 0.7:
        risk = "MODERATE"
        worst = max(correlations, key=correlations.get)
        detail = (f"Moderate correlation ({max_corr:.2f}) with {worst}. "
                  f"They tend to move in the same direction. Watch total exposure.")
    elif max_corr > 0.5:
        risk = "LOW"
        detail = f"Low correlation with existing positions. Good diversification."
    else:
        risk = "CLEAR"
        detail = f"Minimal correlation with portfolio. Excellent diversification."

    return {
        "max_correlation": round(max_corr, 3),
        "avg_correlation": round(avg_corr, 3),
        "correlations": {k: round(v, 3) for k, v in correlations.items()},
        "high_corr_pairs": high_corr_pairs,
        "risk": risk,
        "detail": detail,
    }


if __name__ == "__main__":
    print("=" * 60)
    print("  SwingEdge — Correlation Analysis Test")
    print("=" * 60)

    # Test pairwise
    pairs = [("AAPL", "MSFT"), ("AAPL", "XOM"), ("JNJ", "PFE"), ("NVDA", "AMD")]
    print("\n  Pairwise Correlations:")
    for t1, t2 in pairs:
        corr = calculate_correlation(t1, t2)
        bar = "█" * int(abs(corr) * 20)
        print(f"    {t1:6s} vs {t2:6s}: {corr:+.3f} {bar}")

    # Test portfolio check
    print("\n  Portfolio Correlation Check:")
    portfolio = ["JNJ", "WMT", "AAPL"]
    for new in ["ABBV", "NVDA", "XOM", "PFE"]:
        result = check_portfolio_correlation(new, portfolio)
        emoji = "🔴" if result["risk"] == "HIGH" else "🟡" if result["risk"] == "MODERATE" else "🟢"
        print(f"    {emoji} Adding {new} to [{', '.join(portfolio)}]: {result['risk']}")
        print(f"      {result['detail']}")