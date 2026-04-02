"""
SwingEdge — Walk-Forward Optimization
Prevents overfitting by training on rolling windows and testing on out-of-sample data.
This is how institutional quant funds validate their models.
"""

import pandas as pd
import numpy as np
import sys, os
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ml.model import SwingEdgeModel
from ml.features import engineer_features, create_labels, get_feature_columns
from signals.confluence import apply_all_indicators
from data.fetcher import fetch_single


def walk_forward_test(tickers: list, train_months: int = 12,
                       test_months: int = 3, n_walks: int = 4) -> dict:
    """
    Walk-forward optimization: train on rolling windows, test on next period.
    
    For each walk:
      1. Train on [start → start + train_months]
      2. Test on [start + train_months → start + train_months + test_months]
      3. Slide window forward by test_months
      4. Repeat
    
    This simulates how the model would have performed in real-time,
    not just on historical data it's already seen.
    
    Args:
        tickers: Stocks to use for training/testing.
        train_months: Training window in months.
        test_months: Testing window in months.
        n_walks: Number of walk-forward iterations.
    
    Returns:
        Dict with per-walk results and aggregate statistics.
    """
    print(f"\n{'═' * 60}")
    print(f"  Walk-Forward Optimization")
    print(f"  {n_walks} walks | {train_months}mo train | {test_months}mo test")
    print(f"  {len(tickers)} stocks")
    print(f"{'═' * 60}")

    # Fetch all data once
    all_data = {}
    for ticker in tickers:
        df = fetch_single(ticker, period="5y")
        if df.empty or len(df) < 200:
            continue
        df = apply_all_indicators(df)

        try:
            from ml.advanced_features import (
                detect_market_regime, add_advanced_pattern_features
            )
            df = detect_market_regime(df)
            df = add_advanced_pattern_features(df)
        except:
            pass

        df = engineer_features(df)
        df = create_labels(df)
        all_data[ticker] = df

    if not all_data:
        return {"error": "No data available"}

    # Combine all stocks
    combined = pd.concat(all_data.values(), ignore_index=False)
    combined = combined.sort_index()

    # Get date range
    start_date = combined.index.min()
    end_date = combined.index.max()
    total_days = (end_date - start_date).days

    # Calculate walk windows
    train_days = train_months * 21  # Approximate trading days
    test_days = test_months * 21

    walks = []
    feature_cols = get_feature_columns()

    try:
        from ml.advanced_features import get_enhanced_feature_columns
        feature_cols = get_enhanced_feature_columns()
    except:
        pass

    available_cols = [c for c in feature_cols if c in combined.columns]

    for walk in range(n_walks):
        walk_start = start_date + pd.Timedelta(days=walk * test_days * 1.5)
        train_end = walk_start + pd.Timedelta(days=train_days * 1.5)
        test_end = train_end + pd.Timedelta(days=test_days * 1.5)

        if test_end > end_date:
            break

        # Split data
        train_data = combined[(combined.index >= walk_start) & (combined.index < train_end)]
        test_data = combined[(combined.index >= train_end) & (combined.index < test_end)]

        # Prepare features
        train_subset = train_data[available_cols + ["Label"]].dropna()
        test_subset = test_data[available_cols + ["Label"]].dropna()

        if len(train_subset) < 50 or len(test_subset) < 10:
            continue

        X_train = train_subset[available_cols]
        y_train = train_subset["Label"]
        X_test = test_subset[available_cols]
        y_test = test_subset["Label"]

        # Train model on this window
        model = SwingEdgeModel()
        from sklearn.preprocessing import StandardScaler
        from sklearn.metrics import accuracy_score

        scaler = StandardScaler()
        X_train_s = scaler.fit_transform(X_train)
        X_test_s = scaler.transform(X_test)

        model.model.fit(X_train_s, y_train)
        y_pred = model.model.predict(X_test_s)
        y_proba = model.model.predict_proba(X_test_s)[:, 1]

        accuracy = accuracy_score(y_test, y_pred)

        # High confidence accuracy
        high_conf = y_proba >= 0.6
        hc_acc = accuracy_score(y_test[high_conf], y_pred[high_conf]) if high_conf.any() else 0
        hc_count = int(high_conf.sum())

        # Win rate of predictions
        predicted_wins = y_pred == 1
        actual_wins = y_test == 1
        if predicted_wins.any():
            precision = float((predicted_wins & actual_wins).sum() / predicted_wins.sum())
        else:
            precision = 0

        walk_result = {
            "walk": walk + 1,
            "train_start": walk_start.strftime("%Y-%m-%d"),
            "train_end": train_end.strftime("%Y-%m-%d"),
            "test_start": train_end.strftime("%Y-%m-%d"),
            "test_end": test_end.strftime("%Y-%m-%d"),
            "train_samples": len(X_train),
            "test_samples": len(X_test),
            "accuracy": round(accuracy, 3),
            "precision": round(precision, 3),
            "high_conf_accuracy": round(hc_acc, 3),
            "high_conf_count": hc_count,
            "base_win_rate": round(float(y_test.mean()), 3),
        }

        walks.append(walk_result)
        print(f"\n  Walk {walk+1}: {walk_start.strftime('%Y-%m')} → {test_end.strftime('%Y-%m')}")
        print(f"    Train: {len(X_train)} | Test: {len(X_test)}")
        print(f"    Accuracy: {accuracy:.1%} | Precision: {precision:.1%}")
        print(f"    High-Conf: {hc_acc:.1%} ({hc_count} trades)")
        print(f"    Base Rate: {y_test.mean():.1%}")

    if not walks:
        return {"error": "Not enough data for walk-forward"}

    # Aggregate results
    avg_accuracy = np.mean([w["accuracy"] for w in walks])
    avg_precision = np.mean([w["precision"] for w in walks])
    avg_hc_acc = np.mean([w["high_conf_accuracy"] for w in walks if w["high_conf_accuracy"] > 0])
    consistency = np.std([w["accuracy"] for w in walks])

    # Degradation check — does performance drop in later walks?
    first_half = np.mean([w["accuracy"] for w in walks[:len(walks)//2]])
    second_half = np.mean([w["accuracy"] for w in walks[len(walks)//2:]])
    degradation = round((second_half - first_half) * 100, 1)

    aggregate = {
        "total_walks": len(walks),
        "avg_accuracy": round(avg_accuracy, 3),
        "avg_precision": round(avg_precision, 3),
        "avg_high_conf_accuracy": round(avg_hc_acc, 3) if not np.isnan(avg_hc_acc) else 0,
        "consistency": round(consistency, 3),
        "degradation": degradation,
        "overfit_risk": "LOW" if consistency < 0.05 and degradation > -5 else
                        "MODERATE" if consistency < 0.1 else "HIGH",
        "detail": _build_wf_detail(avg_accuracy, consistency, degradation),
    }

    print(f"\n{'═' * 60}")
    print(f"  Aggregate Results:")
    print(f"    Avg Accuracy:    {avg_accuracy:.1%}")
    print(f"    Avg Precision:   {avg_precision:.1%}")
    print(f"    Consistency:     {consistency:.3f} (lower = more stable)")
    print(f"    Degradation:     {degradation:+.1f}%")
    print(f"    Overfit Risk:    {aggregate['overfit_risk']}")
    print(f"{'═' * 60}")

    return {"walks": walks, "aggregate": aggregate}


def _build_wf_detail(accuracy, consistency, degradation):
    parts = []

    if accuracy >= 0.7:
        parts.append(f"Model accuracy ({accuracy:.0%}) is strong across multiple time periods.")
    elif accuracy >= 0.6:
        parts.append(f"Model accuracy ({accuracy:.0%}) is moderate — usable but not dominant.")
    else:
        parts.append(f"Model accuracy ({accuracy:.0%}) is weak — signals should be confirmed by other indicators.")

    if consistency < 0.03:
        parts.append("Very consistent performance across all windows — low variance.")
    elif consistency < 0.07:
        parts.append("Reasonably consistent — some variation between periods but stable.")
    else:
        parts.append("High variance between periods — model may be sensitive to market conditions.")

    if degradation > 2:
        parts.append("Performance IMPROVED in recent periods — model adapts well.")
    elif degradation > -3:
        parts.append("No significant degradation over time — model is stable.")
    else:
        parts.append(f"Performance degraded {abs(degradation):.1f}% in recent periods — possible overfitting to older data.")

    return " ".join(parts)


if __name__ == "__main__":
    tickers = ["AAPL", "MSFT", "GOOGL", "AMZN", "NVDA",
               "JPM", "XOM", "JNJ", "PG", "HD"]

    result = walk_forward_test(tickers, train_months=12, test_months=3, n_walks=4)

    if "error" not in result:
        print(f"\n  Overfit Assessment: {result['aggregate']['overfit_risk']}")
        print(f"  {result['aggregate']['detail']}")