"""
SwingEdge — Stock Screener
Scans the full universe, scores every stock, and ranks the best setups.
"""

import pandas as pd
import numpy as np
import time
import sys, os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config.settings import TOP_N_RESULTS, ML_MIN_CONFIDENCE
from config.tickers import get_universe
from data.fetcher import fetch_single, get_current_price
from signals.confluence import apply_all_indicators, score_setup
from signals.entry_exit import calculate_entry_exit
from ml.features import engineer_features, create_labels, prepare_training_data, get_feature_columns
from ml.model import SwingEdgeModel


def scan_universe(markets: list = None, top_n: int = TOP_N_RESULTS,
                   use_ml: bool = True, train_tickers: list = None) -> dict:
    """
    Full pipeline: scan every ticker, score, rank, and return the best setups.
    
    Args:
        markets: List of market keys ("sp500", "asx200", "custom").
        top_n: Number of top setups to return.
        use_ml: Whether to apply ML scoring on top of confluence.
        train_tickers: Tickers to use for ML training. If None, uses a default set.
    
    Returns:
        Dict with ranked setups, scan stats, and ML model info.
    """
    tickers = get_universe(markets)
    print(f"\n{'═' * 60}")
    print(f"  SwingEdge — Scanning {len(tickers)} stocks")
    print(f"{'═' * 60}")

    # ── Step 1: Train ML model (if enabled) ──
    model = None
    if use_ml:
        model = _train_model(train_tickers)

    # ── Step 2: Scan all tickers ──
    results = []
    failed = []
    start_time = time.time()

    for i, ticker in enumerate(tickers, 1):
        print(f"  [{i}/{len(tickers)}] Scanning {ticker}...", end="")

        try:
            df = fetch_single(ticker, period="6mo")
            if df.empty or len(df) < 50:
                print(" SKIP (insufficient data)")
                failed.append(ticker)
                continue

            # Apply indicators
            df = apply_all_indicators(df)

            # Confluence score
            confluence = score_setup(df)
            score = confluence["score"]
            verdict = confluence["verdict"]

            # ML prediction (if model available)
            ml_prob = 0.5
            ml_confidence = "N/A"
            if model and model.is_trained:
                df_feat = engineer_features(df)
                feature_cols = get_feature_columns()
                available_cols = [c for c in feature_cols if c in df_feat.columns]
                latest_features = df_feat[available_cols].tail(1).fillna(0)
                ml_result = model.predict(latest_features)
                ml_prob = ml_result["probability"]
                ml_confidence = ml_result["confidence"]

            # Combined score: confluence + ML boost
            combined_score = _combine_scores(score, ml_prob, use_ml)

            # Entry/Exit calculation
            trade = calculate_entry_exit(df, confluence)

            current = df["Close"].iloc[-1]

            results.append({
                "ticker": ticker,
                "price": round(current, 2),
                "confluence_score": score,
                "ml_probability": round(ml_prob, 3),
                "ml_confidence": ml_confidence,
                "combined_score": combined_score,
                "verdict": verdict,
                "trend": confluence.get("trend", "UNKNOWN"),
                "bullish_signals": confluence.get("bullish_signals", 0),
                "bearish_signals": confluence.get("bearish_signals", 0),
                "entry": trade.get("entry", 0),
                "stop_loss": trade.get("stop_loss", 0),
                "risk_pct": trade.get("risk_pct", 0),
                "targets": trade.get("targets", []),
                "position_sizing": trade.get("position_sizing", {}),
                "indicators": confluence.get("indicators", {}),
                "details": confluence.get("details", []),
                "raw_signals": confluence.get("raw_signals", {}),
            })

            emoji = "🟢" if combined_score >= 40 else "🟡" if combined_score >= 10 else "🔴"
            print(f" {emoji} Score: {combined_score:.1f} | {verdict}")

        except Exception as e:
            print(f" ERROR: {e}")
            failed.append(ticker)

    elapsed = time.time() - start_time

    # ── Step 3: Rank and return top N ──
    results.sort(key=lambda x: x["combined_score"], reverse=True)
    top_picks = results[:top_n]

    # Filter: only show actionable setups (positive scores)
    actionable = [r for r in results if r["combined_score"] > 0 and
                  r["verdict"] in ("STRONG_BUY", "BUY", "LEAN_BULLISH")]

    print(f"\n{'═' * 60}")
    print(f"  Scan Complete: {len(results)} analyzed, {len(failed)} failed")
    print(f"  Time: {elapsed:.1f}s | Actionable setups: {len(actionable)}")
    print(f"{'═' * 60}")

    return {
        "top_picks": top_picks,
        "actionable": actionable[:top_n],
        "all_results": results,
        "scan_stats": {
            "total_scanned": len(tickers),
            "successful": len(results),
            "failed": len(failed),
            "failed_tickers": failed,
            "actionable_count": len(actionable),
            "elapsed_seconds": round(elapsed, 1),
        },
        "model_stats": model.training_stats if model and model.is_trained else {},
    }


def _train_model(train_tickers: list = None) -> SwingEdgeModel:
    """Train the ML model on a diverse set of stocks."""
    if train_tickers is None:
        # Default: train on a diverse set of liquid stocks
        train_tickers = [
            "AAPL", "MSFT", "GOOGL", "AMZN", "NVDA",
            "JPM", "XOM", "JNJ", "PG", "HD",
        ]

    print(f"\n  Training ML model on {len(train_tickers)} stocks...")

    all_X = []
    all_y = []

    for ticker in train_tickers:
        print(f"    Preparing {ticker}...")
        df = fetch_single(ticker, period="2y")
        if df.empty or len(df) < 100:
            continue

        df = apply_all_indicators(df)
        df = engineer_features(df)
        df = create_labels(df)

        X, y = prepare_training_data(df)
        if len(X) > 0:
            all_X.append(X)
            all_y.append(y)

    if not all_X:
        print("  [WARN] No training data — ML disabled")
        return SwingEdgeModel()

    X_combined = pd.concat(all_X, ignore_index=True)
    y_combined = pd.concat(all_y, ignore_index=True)
    print(f"\n  Combined training data: {len(X_combined)} samples")

    model = SwingEdgeModel()
    model.train(X_combined, y_combined)
    model.save()

    return model


def _combine_scores(confluence_score: float, ml_prob: float,
                     use_ml: bool) -> float:
    """
    Combine confluence score and ML probability into a single ranking score.
    
    Confluence score: -100 to +100 (technical analysis)
    ML probability: 0.0 to 1.0 (historical pattern match)
    
    Combined: weighted blend, normalised to -100 to +100.
    """
    if not use_ml or ml_prob == 0.5:
        return round(confluence_score, 1)

    # ML boost: convert probability to -50 to +50 range
    ml_score = (ml_prob - 0.5) * 100  # 0.7 → +20, 0.3 → -20

    # Weight: 60% confluence, 40% ML
    combined = (confluence_score * 0.6) + (ml_score * 0.4)

    return round(combined, 1)


def print_top_picks(scan_result: dict):
    """Pretty print the top picks from a scan."""
    picks = scan_result.get("actionable", scan_result.get("top_picks", []))

    if not picks:
        print("\n  No actionable setups found.")
        return

    print(f"\n{'═' * 70}")
    print(f"  🏆 SwingEdge — Top {len(picks)} Setups")
    print(f"{'═' * 70}")

    for rank, pick in enumerate(picks, 1):
        print(f"\n  {'─' * 66}")
        print(f"  #{rank} {pick['ticker']} — {pick['verdict']}")
        print(f"  {'─' * 66}")
        print(f"    Price:           ${pick['price']}")
        print(f"    Trend:           {pick['trend']}")
        print(f"    Confluence:      {pick['confluence_score']}")
        print(f"    ML Confidence:   {pick['ml_confidence']} ({pick['ml_probability']:.0%})")
        print(f"    Combined Score:  {pick['combined_score']}")
        print(f"    Signals:         {pick['bullish_signals']} bullish / {pick['bearish_signals']} bearish")

        print(f"\n    📍 Trade Plan:")
        print(f"       Entry:       ${pick['entry']}")
        print(f"       Stop-Loss:   ${pick['stop_loss']} ({pick['risk_pct']}% risk)")

        if pick["targets"]:
            for t in pick["targets"]:
                print(f"       Target {t['tier']}:    ${t['price']} (+{t['upside_pct']}% | R:R {t['rr_ratio']}:1)")

        sizing = pick.get("position_sizing", {})
        if sizing:
            print(f"\n    💰 Position Size:")
            print(f"       Shares: {sizing.get('shares', 0)} | "
                  f"Value: ${sizing.get('position_value', 0):,.2f} | "
                  f"Risk: ${sizing.get('dollar_risk', 0)}")

        if pick.get("details"):
            print(f"\n    📊 Analysis:")
            for detail in pick["details"][:4]:
                print(f"       {detail}")


# ──────────────────────────────────────────────
# Quick test — small scan
# ──────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 60)
    print("  SwingEdge — Screener Test (small sample)")
    print("=" * 60)

    # Small test: scan 10 stocks
    test_tickers = [
        "AAPL", "NVDA", "MSFT", "BHP.AX", "CBA.AX",
        "GOOGL", "AMZN", "JPM", "XOM", "TSLA",
    ]

    # Override universe for testing
    import config.tickers as ticker_config
    ticker_config.CUSTOM = test_tickers

    result = scan_universe(
        markets=["custom"],
        top_n=5,
        use_ml=True,
        train_tickers=["AAPL", "MSFT", "GOOGL", "AMZN", "JPM"],
    )

    print_top_picks(result)

    stats = result["scan_stats"]
    print(f"\n  Scan Stats:")
    print(f"    Scanned:    {stats['successful']}/{stats['total_scanned']}")
    print(f"    Actionable: {stats['actionable_count']}")
    print(f"    Time:       {stats['elapsed_seconds']}s")