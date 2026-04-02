"""
SwingEdge — SQLite Database
Persistent storage for watchlists, trades, settings, and scan history.
"""

import sqlite3
import json
import os
from datetime import datetime

DB_PATH = "output/swingedge.db"


def get_db():
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    return conn


def init_db():
    """Create all tables if they don't exist."""
    conn = get_db()
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS watchlist (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            ticker TEXT NOT NULL UNIQUE,
            added_date TEXT NOT NULL,
            notes TEXT DEFAULT '',
            alert_above REAL DEFAULT NULL,
            alert_below REAL DEFAULT NULL,
            last_score REAL DEFAULT NULL,
            last_verdict TEXT DEFAULT NULL,
            last_price REAL DEFAULT NULL,
            last_scan TEXT DEFAULT NULL
        );

        CREATE TABLE IF NOT EXISTS trades (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            ticker TEXT NOT NULL,
            signal_date TEXT NOT NULL,
            verdict TEXT,
            score REAL,
            entry REAL,
            stop_loss REAL,
            target1 REAL,
            target2 REAL,
            target3 REAL,
            shares INTEGER DEFAULT 0,
            regime TEXT,
            ml_prob REAL,
            status TEXT DEFAULT 'OPEN',
            outcome TEXT,
            exit_price REAL,
            exit_date TEXT,
            pnl_pct REAL,
            pnl_dollar REAL,
            hit_t1 INTEGER DEFAULT 0,
            hit_t2 INTEGER DEFAULT 0,
            hit_t3 INTEGER DEFAULT 0,
            notes TEXT DEFAULT ''
        );

        CREATE TABLE IF NOT EXISTS scan_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            scan_date TEXT NOT NULL,
            scan_type TEXT DEFAULT 'best',
            stocks_scanned INTEGER,
            actionable INTEGER,
            best_ticker TEXT,
            best_score REAL,
            elapsed REAL,
            results_json TEXT
        );

        CREATE TABLE IF NOT EXISTS settings (
            key TEXT PRIMARY KEY,
            value TEXT
        );
    """)
    conn.commit()
    conn.close()


# ── Watchlist Operations ──

def watchlist_add(ticker: str, notes: str = "") -> dict:
    conn = get_db()
    try:
        conn.execute(
            "INSERT OR IGNORE INTO watchlist (ticker, added_date, notes) VALUES (?, ?, ?)",
            (ticker.upper(), datetime.now().isoformat(), notes)
        )
        conn.commit()
        return {"added": ticker.upper()}
    except Exception as e:
        return {"error": str(e)}
    finally:
        conn.close()


def watchlist_remove(ticker: str) -> dict:
    conn = get_db()
    conn.execute("DELETE FROM watchlist WHERE ticker = ?", (ticker.upper(),))
    conn.commit()
    conn.close()
    return {"removed": ticker.upper()}


def watchlist_get() -> list:
    conn = get_db()
    rows = conn.execute("SELECT * FROM watchlist ORDER BY added_date DESC").fetchall()
    conn.close()
    return [dict(r) for r in rows]


def watchlist_update_scan(ticker: str, score: float, verdict: str, price: float):
    conn = get_db()
    conn.execute(
        "UPDATE watchlist SET last_score=?, last_verdict=?, last_price=?, last_scan=? WHERE ticker=?",
        (score, verdict, price, datetime.now().isoformat(), ticker.upper())
    )
    conn.commit()
    conn.close()


def watchlist_set_alerts(ticker: str, above: float = None, below: float = None):
    conn = get_db()
    conn.execute(
        "UPDATE watchlist SET alert_above=?, alert_below=? WHERE ticker=?",
        (above, below, ticker.upper())
    )
    conn.commit()
    conn.close()


# ── Trade Operations ──

def trade_log(ticker: str, verdict: str, score: float, entry: float,
              stop: float, targets: list, shares: int = 0,
              regime: str = "", ml_prob: float = 0) -> dict:
    conn = get_db()
    t1 = targets[0].get("price", 0) if len(targets) > 0 else 0
    t2 = targets[1].get("price", 0) if len(targets) > 1 else 0
    t3 = targets[2].get("price", 0) if len(targets) > 2 else 0

    cursor = conn.execute(
        """INSERT INTO trades (ticker, signal_date, verdict, score, entry, stop_loss,
           target1, target2, target3, shares, regime, ml_prob)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        (ticker.upper(), datetime.now().isoformat(), verdict, score, entry,
         stop, t1, t2, t3, shares, regime, ml_prob)
    )
    trade_id = cursor.lastrowid
    conn.commit()
    conn.close()
    return {"id": trade_id, "ticker": ticker.upper(), "status": "OPEN"}


def trade_close(trade_id: int, exit_price: float, reason: str = "MANUAL") -> dict:
    conn = get_db()
    trade = conn.execute("SELECT * FROM trades WHERE id = ?", (trade_id,)).fetchone()
    if not trade:
        conn.close()
        return {"error": "Trade not found"}

    entry = trade["entry"]
    shares = trade["shares"] or 1
    pnl_pct = round(((exit_price - entry) / entry) * 100, 2)
    pnl_dollar = round((exit_price - entry) * shares, 2)

    hit_t1 = 1 if exit_price >= (trade["target1"] or 9999999) else 0
    hit_t2 = 1 if exit_price >= (trade["target2"] or 9999999) else 0
    hit_t3 = 1 if exit_price >= (trade["target3"] or 9999999) else 0

    conn.execute(
        """UPDATE trades SET status='CLOSED', outcome=?, exit_price=?, exit_date=?,
           pnl_pct=?, pnl_dollar=?, hit_t1=?, hit_t2=?, hit_t3=? WHERE id=?""",
        (reason, exit_price, datetime.now().isoformat(),
         pnl_pct, pnl_dollar, hit_t1, hit_t2, hit_t3, trade_id)
    )
    conn.commit()
    conn.close()
    return {"id": trade_id, "pnl_pct": pnl_pct, "pnl_dollar": pnl_dollar, "outcome": reason}


def trade_get_all() -> list:
    conn = get_db()
    rows = conn.execute("SELECT * FROM trades ORDER BY signal_date DESC").fetchall()
    conn.close()
    return [dict(r) for r in rows]


def trade_get_open() -> list:
    conn = get_db()
    rows = conn.execute("SELECT * FROM trades WHERE status='OPEN' ORDER BY signal_date DESC").fetchall()
    conn.close()
    return [dict(r) for r in rows]


def trade_get_stats() -> dict:
    conn = get_db()
    closed = conn.execute("SELECT * FROM trades WHERE status='CLOSED'").fetchall()
    open_trades = conn.execute("SELECT * FROM trades WHERE status='OPEN'").fetchall()
    conn.close()

    if not closed:
        return {"total": len(open_trades), "open": len(open_trades), "closed": 0}

    wins = [t for t in closed if (t["pnl_pct"] or 0) > 0]
    losses = [t for t in closed if (t["pnl_pct"] or 0) <= 0]

    return {
        "total": len(closed) + len(open_trades),
        "open": len(open_trades),
        "closed": len(closed),
        "wins": len(wins),
        "losses": len(losses),
        "win_rate": round(len(wins) / len(closed) * 100, 1) if closed else 0,
        "avg_win": round(sum(t["pnl_pct"] for t in wins) / len(wins), 2) if wins else 0,
        "avg_loss": round(sum(t["pnl_pct"] for t in losses) / len(losses), 2) if losses else 0,
        "total_pnl": round(sum(t["pnl_pct"] or 0 for t in closed), 2),
        "total_dollar": round(sum(t["pnl_dollar"] or 0 for t in closed), 2),
        "t1_rate": round(sum(1 for t in closed if t["hit_t1"]) / len(closed) * 100, 1),
        "t2_rate": round(sum(1 for t in closed if t["hit_t2"]) / len(closed) * 100, 1),
        "best_trade": max((t["pnl_pct"] or 0) for t in closed) if closed else 0,
        "worst_trade": min((t["pnl_pct"] or 0) for t in closed) if closed else 0,
    }


# ── Scan History ──

def scan_log(scan_type: str, stocks_scanned: int, actionable: int,
             best_ticker: str, best_score: float, elapsed: float, results: list = None):
    conn = get_db()
    conn.execute(
        """INSERT INTO scan_history (scan_date, scan_type, stocks_scanned, actionable,
           best_ticker, best_score, elapsed, results_json)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
        (datetime.now().isoformat(), scan_type, stocks_scanned, actionable,
         best_ticker, best_score, elapsed,
         json.dumps(results[:10], default=str) if results else None)
    )
    conn.commit()
    conn.close()


def scan_get_history(limit: int = 20) -> list:
    conn = get_db()
    rows = conn.execute(
        "SELECT * FROM scan_history ORDER BY scan_date DESC LIMIT ?", (limit,)
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


# ── Settings ──

def setting_get(key: str, default: str = None) -> str:
    conn = get_db()
    row = conn.execute("SELECT value FROM settings WHERE key = ?", (key,)).fetchone()
    conn.close()
    return row["value"] if row else default


def setting_set(key: str, value: str):
    conn = get_db()
    conn.execute("INSERT OR REPLACE INTO settings (key, value) VALUES (?, ?)", (key, value))
    conn.commit()
    conn.close()


# Initialize on import
init_db()