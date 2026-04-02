"""
SwingEdge — Portfolio Risk Manager
Tracks open positions and prevents over-concentration.
"""

import sys, os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from indicators.sectors import get_sector_for_ticker


class PortfolioRisk:
    """Manages portfolio-level risk constraints."""

    # Class-level storage (persists during server runtime)
    _positions = []
    _max_positions = 5
    _max_sector_exposure = 0.4  # Max 40% in one sector
    _max_correlation_overlap = 3  # Max 3 stocks from same sector

    @classmethod
    def add_position(cls, ticker: str, entry: float, shares: int, stop: float):
        cls._positions.append({
            "ticker": ticker,
            "entry": entry,
            "shares": shares,
            "stop": stop,
            "sector": get_sector_for_ticker(ticker),
        })

    @classmethod
    def remove_position(cls, ticker: str):
        cls._positions = [p for p in cls._positions if p["ticker"] != ticker]

    @classmethod
    def get_positions(cls):
        return cls._positions.copy()

    @classmethod
    def clear(cls):
        cls._positions = []

    @classmethod
    def check_new_trade(cls, ticker: str, entry: float, shares: int,
                         account_size: float = 10000) -> dict:
        """
        Check if a new trade passes portfolio risk rules.
        
        Returns:
            Dict with approval status, warnings, and adjustments.
        """
        warnings = []
        approved = True
        adjusted_shares = shares
        sector = get_sector_for_ticker(ticker)

        # Rule 1: Max positions
        if len(cls._positions) >= cls._max_positions:
            approved = False
            warnings.append({
                "rule": "MAX_POSITIONS",
                "text": f"You already have {len(cls._positions)} open positions (max {cls._max_positions}). Close a position before opening a new one.",
                "severity": "block",
            })

        # Rule 2: Duplicate ticker
        existing_tickers = [p["ticker"] for p in cls._positions]
        if ticker in existing_tickers:
            warnings.append({
                "rule": "DUPLICATE",
                "text": f"You already have an open position in {ticker}. Adding to a losing position is usually a mistake.",
                "severity": "warn",
            })

        # Rule 3: Sector concentration
        sector_count = sum(1 for p in cls._positions if p["sector"] == sector)
        if sector_count >= cls._max_correlation_overlap:
            approved = False
            warnings.append({
                "rule": "SECTOR_CONCENTRATION",
                "text": f"You already have {sector_count} positions in {sector}. Max {cls._max_correlation_overlap} per sector to avoid correlation risk.",
                "severity": "block",
            })
        elif sector_count >= 2:
            warnings.append({
                "rule": "SECTOR_WARNING",
                "text": f"You have {sector_count} positions in {sector} already. Consider diversifying.",
                "severity": "warn",
            })

        # Rule 4: Total portfolio exposure
        current_exposure = sum(p["entry"] * p["shares"] for p in cls._positions)
        new_exposure = entry * shares
        total = current_exposure + new_exposure
        exposure_pct = (total / account_size) * 100

        if exposure_pct > 150:
            # Reduce shares to fit within limits
            max_new = max(1, int((account_size * 1.5 - current_exposure) / entry))
            adjusted_shares = min(shares, max_new)
            warnings.append({
                "rule": "OVEREXPOSURE",
                "text": f"Total exposure would be {exposure_pct:.0f}% of account. Reducing to {adjusted_shares} shares.",
                "severity": "adjust",
            })

        # Rule 5: Total risk
        current_risk = sum(abs(p["entry"] - p["stop"]) * p["shares"] for p in cls._positions)
        new_risk = abs(entry - (entry * 0.95)) * adjusted_shares  # Approximate
        total_risk_pct = ((current_risk + new_risk) / account_size) * 100

        if total_risk_pct > 10:
            warnings.append({
                "rule": "TOTAL_RISK",
                "text": f"Total portfolio risk at {total_risk_pct:.1f}% of account. Professional limit is 6-10%.",
                "severity": "warn",
            })

        return {
            "approved": approved,
            "adjusted_shares": adjusted_shares,
            "warnings": warnings,
            "portfolio_stats": {
                "open_positions": len(cls._positions),
                "total_exposure": round(current_exposure, 2),
                "exposure_pct": round((current_exposure / account_size) * 100, 1),
                "sectors": list(set(p["sector"] for p in cls._positions)),
            },
        }