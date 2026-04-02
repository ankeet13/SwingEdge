"""
SwingEdge — Trade Tracker
Logs trades and measures historical accuracy of SwingEdge signals.
"""

import json
import os
from datetime import datetime
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

TRACKER_FILE = "output/trade_history.json"


class TradeTracker:
    """Tracks trade signals and outcomes for accuracy measurement."""

    @classmethod
    def _load(cls):
        if os.path.exists(TRACKER_FILE):
            with open(TRACKER_FILE, "r") as f:
                return json.load(f)
        return {"trades": [], "stats": {}}

    @classmethod
    def _save(cls, data):
        os.makedirs(os.path.dirname(TRACKER_FILE), exist_ok=True)
        with open(TRACKER_FILE, "w") as f:
            json.dump(data, f, indent=2, default=str)

    @classmethod
    def log_signal(cls, ticker: str, verdict: str, score: float,
                    entry: float, stop: float, targets: list,
                    regime: str = "", ml_prob: float = 0) -> dict:
        """Log a new trade signal."""
        data = cls._load()

        trade = {
            "id": len(data["trades"]) + 1,
            "ticker": ticker,
            "signal_date": datetime.now().isoformat(),
            "verdict": verdict,
            "score": score,
            "entry": entry,
            "stop": stop,
            "targets": [t.get("price", 0) for t in targets[:3]],
            "regime": regime,
            "ml_prob": ml_prob,
            "status": "OPEN",
            "outcome": None,
            "exit_price": None,
            "exit_date": None,
            "pnl_pct": None,
            "hit_t1": False,
            "hit_t2": False,
            "hit_t3": False,
            "stopped_out": False,
        }

        data["trades"].append(trade)
        cls._save(data)
        return trade

    @classmethod
    def update_trade(cls, trade_id: int, current_price: float) -> dict:
        """Update a trade's status based on current price."""
        data = cls._load()

        for trade in data["trades"]:
            if trade["id"] == trade_id and trade["status"] == "OPEN":
                entry = trade["entry"]
                stop = trade["stop"]
                targets = trade["targets"]

                # Check stop
                if current_price <= stop:
                    trade["status"] = "CLOSED"
                    trade["outcome"] = "STOPPED_OUT"
                    trade["stopped_out"] = True
                    trade["exit_price"] = stop
                    trade["exit_date"] = datetime.now().isoformat()
                    trade["pnl_pct"] = round(((stop - entry) / entry) * 100, 2)

                # Check targets
                if len(targets) > 0 and current_price >= targets[0]:
                    trade["hit_t1"] = True
                if len(targets) > 1 and current_price >= targets[1]:
                    trade["hit_t2"] = True
                if len(targets) > 2 and current_price >= targets[2]:
                    trade["hit_t3"] = True
                    trade["status"] = "CLOSED"
                    trade["outcome"] = "TARGET_HIT"
                    trade["exit_price"] = targets[2]
                    trade["exit_date"] = datetime.now().isoformat()
                    trade["pnl_pct"] = round(((targets[2] - entry) / entry) * 100, 2)

                cls._save(data)
                return trade

        return {"error": "Trade not found or already closed"}

    @classmethod
    def close_trade(cls, trade_id: int, exit_price: float, reason: str = "MANUAL") -> dict:
        """Manually close a trade."""
        data = cls._load()

        for trade in data["trades"]:
            if trade["id"] == trade_id:
                trade["status"] = "CLOSED"
                trade["outcome"] = reason
                trade["exit_price"] = exit_price
                trade["exit_date"] = datetime.now().isoformat()
                trade["pnl_pct"] = round(((exit_price - trade["entry"]) / trade["entry"]) * 100, 2)
                cls._save(data)
                return trade

        return {"error": "Trade not found"}

    @classmethod
    def get_history(cls) -> dict:
        """Get all trade history with performance stats."""
        data = cls._load()
        trades = data["trades"]

        if not trades:
            return {"trades": [], "stats": {"total": 0}}

        closed = [t for t in trades if t["status"] == "CLOSED"]
        open_trades = [t for t in trades if t["status"] == "OPEN"]

        if closed:
            wins = [t for t in closed if t.get("pnl_pct", 0) > 0]
            losses = [t for t in closed if t.get("pnl_pct", 0) <= 0]
            win_rate = len(wins) / len(closed) * 100 if closed else 0
            avg_win = sum(t["pnl_pct"] for t in wins) / len(wins) if wins else 0
            avg_loss = sum(t["pnl_pct"] for t in losses) / len(losses) if losses else 0
            total_pnl = sum(t.get("pnl_pct", 0) for t in closed)
            t1_hits = sum(1 for t in closed if t.get("hit_t1"))
            t2_hits = sum(1 for t in closed if t.get("hit_t2"))
            t3_hits = sum(1 for t in closed if t.get("hit_t3"))

            stats = {
                "total": len(trades),
                "open": len(open_trades),
                "closed": len(closed),
                "wins": len(wins),
                "losses": len(losses),
                "win_rate": round(win_rate, 1),
                "avg_win": round(avg_win, 2),
                "avg_loss": round(avg_loss, 2),
                "total_pnl": round(total_pnl, 2),
                "t1_hit_rate": round(t1_hits / len(closed) * 100, 1) if closed else 0,
                "t2_hit_rate": round(t2_hits / len(closed) * 100, 1) if closed else 0,
                "t3_hit_rate": round(t3_hits / len(closed) * 100, 1) if closed else 0,
            }
        else:
            stats = {"total": len(trades), "open": len(open_trades), "closed": 0}

        return {"trades": trades, "stats": stats}

    @classmethod
    def clear(cls):
        cls._save({"trades": [], "stats": {}})