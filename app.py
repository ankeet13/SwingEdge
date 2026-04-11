"""
SwingEdge — Flask API Backend
"""

import sys
import os
import json
import time
import math
import numpy as np
import pandas as pd
from datetime import datetime
from flask import Flask, request, send_from_directory, Response
from flask_cors import CORS

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config.tickers import get_universe
import config.tickers as ticker_config
from data.fetcher import fetch_single, get_current_price
from signals.confluence import apply_all_indicators, score_setup
from signals.entry_exit import calculate_entry_exit, calculate_position_size
from ml.features import engineer_features, create_labels, prepare_training_data, get_feature_columns
from ml.model import SwingEdgeModel
from ml.backtest import backtest_stock
from flask import Flask, request, Response, send_from_directory

app = Flask(__name__, static_folder="frontend", static_url_path="")
CORS(app)

model = None
model_trained = False


def safe_json(obj):
    if isinstance(obj, dict):
        return {str(k): safe_json(v) for k, v in obj.items()}
    elif isinstance(obj, (list, tuple)):
        return [safe_json(i) for i in obj]
    elif isinstance(obj, (np.integer,)):
        return int(obj)
    elif isinstance(obj, (np.floating,)):
        v = float(obj)
        if math.isnan(v) or math.isinf(v):
            return None
        return v
    elif isinstance(obj, (np.bool_,)):
        return bool(obj)
    elif isinstance(obj, np.ndarray):
        return safe_json(obj.tolist())
    elif isinstance(obj, pd.Timestamp):
        return obj.isoformat()
    elif isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            return None
        return obj
    elif isinstance(obj, (bool, int, str)) or obj is None:
        return obj
    else:
        return str(obj)


def json_response(data, status=200):
    clean = safe_json(data)
    return Response(
        json.dumps(clean, ensure_ascii=False),
        status=status,
        mimetype="application/json"
    )


@app.route("/")
def serve_frontend():
    return send_from_directory("frontend", "index.html")


@app.route("/api/scan/single", methods=["POST"])
def scan_single():
    data = request.json or {}
    ticker = data.get("ticker", "").upper().strip()
    account_size = float(data.get("account_size", 10000))

    if not ticker:
        return json_response({"error": "No ticker provided"}, 400)

    try:
        start = time.time()

        df = fetch_single(ticker, period="6mo")
        if df.empty:
            return json_response({"error": f"No data found for {ticker}"}, 404)
        if len(df) < 50:
            return json_response({"error": f"Insufficient data for {ticker}"}, 400)

        df = apply_all_indicators(df)

        # Advanced features
        rs_data = {"rs_score": 0, "rs_rank": "N/A", "detail": ""}
        regime = "UNKNOWN"
        adx_val = 0
        weekly_trend = 0
        mtf_aligned = 0

        try:
            from ml.advanced_features import (
                add_multi_timeframe, detect_market_regime,
                calculate_relative_strength, add_advanced_pattern_features
            )
            df = add_multi_timeframe(df, ticker)
            df = detect_market_regime(df)
            df = add_advanced_pattern_features(df)
            rs_data = calculate_relative_strength(ticker)
            regime = str(df["Regime"].iloc[-1]) if "Regime" in df.columns else "UNKNOWN"
            adx_val = round(float(df["ADX"].iloc[-1]), 1) if "ADX" in df.columns and not _isnan(df["ADX"].iloc[-1]) else 0
            weekly_trend = int(df["Weekly_Trend"].iloc[-1]) if "Weekly_Trend" in df.columns else 0
            mtf_aligned = int(df["MTF_Aligned"].iloc[-1]) if "MTF_Aligned" in df.columns else 0
        except Exception as adv_err:
            print(f"  Advanced features partial: {adv_err}")

        confluence = score_setup(df)
        trade = calculate_entry_exit(df, confluence)

        # Earnings check
        earnings_data = {"risk": "UNKNOWN", "detail": ""}
        try:
            from indicators.earnings import check_earnings
            earnings_data = check_earnings(ticker)
        except:
            pass

        # Options flow
        options_data = {"signal": 0, "sentiment": "N/A", "detail": ""}
        try:
            from indicators.options_flow import analyze_options_flow
            options_data = analyze_options_flow(ticker)
        except:
            pass

        # News sentiment
        news_data = {"signal": 0, "sentiment": "N/A", "detail": ""}
        try:
            from indicators.news_sentiment import analyze_news_sentiment
            news_data = analyze_news_sentiment(ticker)
        except:
            pass

        # Trade management plan
        try:
            from signals.trade_management import generate_trade_plan
            trade_plan = generate_trade_plan(trade, confluence)
        except:
            trade_plan = {}

        if account_size != 10000 and "entry" in trade and "stop_loss" in trade:
            trade["position_sizing"] = calculate_position_size(
                trade["entry"], trade["stop_loss"], account_size=account_size
            )

        # Monte Carlo simulation
        mc_data = {}
        try:
            from ml.monte_carlo import run_monte_carlo
            mc_data = run_monte_carlo(
                df, trade["entry"], trade["stop_loss"],
                trade.get("targets", []), days=20, n_simulations=3000
            )
        except:
            pass

        ml_result = {"probability": 0.5, "confidence": "N/A", "detail": "Model not loaded"}
        if model and model.is_trained:
            df_feat = engineer_features(df)
            try:
                from ml.advanced_features import get_enhanced_feature_columns
                feature_cols = get_enhanced_feature_columns()
            except:
                feature_cols = get_feature_columns()
            available = [c for c in feature_cols if c in df_feat.columns]
            latest = df_feat[available].tail(1).fillna(0)
            ml_result = model.predict(latest)

        chart_data = []
        for idx, row in df.tail(60).iterrows():
            chart_data.append({
                "date": idx.strftime("%Y-%m-%d"),
                "open": round(float(row["Open"]), 2),
                "high": round(float(row["High"]), 2),
                "low": round(float(row["Low"]), 2),
                "close": round(float(row["Close"]), 2),
                "volume": int(row["Volume"]),
                "ema20": round(float(row["EMA_20"]), 2) if "EMA_20" in row and not _isnan(row["EMA_20"]) else None,
                "ema50": round(float(row["EMA_50"]), 2) if "EMA_50" in row and not _isnan(row["EMA_50"]) else None,
                "rsi": round(float(row["RSI"]), 1) if "RSI" in row and not _isnan(row["RSI"]) else None,
                "bb_upper": round(float(row["BB_Upper"]), 2) if "BB_Upper" in row and not _isnan(row["BB_Upper"]) else None,
                "bb_lower": round(float(row["BB_Lower"]), 2) if "BB_Lower" in row and not _isnan(row["BB_Lower"]) else None,
            })

        elapsed = time.time() - start

        return json_response({
            "ticker": ticker,
            "price": round(float(df["Close"].iloc[-1]), 2),
            "confluence": confluence,
            "trade": trade,
            "ml": ml_result,
            "chart": chart_data,
            "elapsed": round(elapsed, 2),
            "timestamp": datetime.now().isoformat(),
            "regime": regime,
            "monte_carlo": mc_data,
            "news_sentiment": news_data,
            "earnings": earnings_data,
            "options_flow": options_data,
            "adx": adx_val,
            "trade_plan": trade_plan,
            "weekly_trend": weekly_trend,
            "mtf_aligned": mtf_aligned,
            "relative_strength": rs_data,
        })

    except Exception as e:
        import traceback
        traceback.print_exc()
        return json_response({"error": str(e)}, 500)


@app.route("/api/scan/batch", methods=["POST"])
def scan_batch():
    data = request.json or {}
    tickers = data.get("tickers", [])
    market = data.get("market", None)

    if market:
        tickers = get_universe([market])
    if not tickers:
        return json_response({"error": "No tickers provided"}, 400)

    tickers = tickers[:50]
    results = []
    start = time.time()

    import concurrent.futures

    def analyze_batch_ticker(ticker):
        try:
            df = fetch_single(ticker, period="6mo")
            if df.empty or len(df) < 50:
                return None

            df = apply_all_indicators(df)
            confluence = score_setup(df)
            trade = calculate_entry_exit(df, confluence)

            ml_prob = 0.5
            ml_conf = "N/A"
            if model and model.is_trained:
                df_feat = engineer_features(df)
                feature_cols = get_feature_columns()
                available = [c for c in feature_cols if c in df_feat.columns]
                latest = df_feat[available].tail(1).fillna(0)
                ml_res = model.predict(latest)
                ml_prob = ml_res["probability"]
                ml_conf = ml_res["confidence"]

            combined = _combine(confluence["score"], ml_prob)

            return {
                "ticker": ticker,
                "price": round(float(df["Close"].iloc[-1]), 2),
                "trend": confluence.get("trend", "UNKNOWN"),
                "confluence_score": float(confluence["score"]),
                "ml_probability": round(float(ml_prob), 3),
                "ml_confidence": ml_conf,
                "combined_score": float(combined),
                "verdict": confluence["verdict"],
                "bullish": int(confluence.get("bullish_signals", 0)),
                "bearish": int(confluence.get("bearish_signals", 0)),
                "entry": float(trade.get("entry", 0)),
                "stop_loss": float(trade.get("stop_loss", 0)),
                "risk_pct": float(trade.get("risk_pct", 0)),
                "targets": trade.get("targets", []),
                "raw_signals": confluence.get("raw_signals", {}),
                "details": confluence.get("details", []),
            }
        except:
            return None

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as executor:
        futures = {executor.submit(analyze_batch_ticker, t): t for t in tickers}
        for future in concurrent.futures.as_completed(futures):
            result = future.result()
            if result is not None:
                results.append(result)

    results.sort(key=lambda x: x["combined_score"], reverse=True)
    elapsed = time.time() - start

    actionable = [r for r in results if r["combined_score"] > 0 and
                  r["verdict"] in ("STRONG_BUY", "BUY", "LEAN_BULLISH")]

    return json_response({
        "results": results,
        "actionable": actionable,
        "total": len(results),
        "actionable_count": len(actionable),
        "elapsed": round(elapsed, 2),
    })


@app.route("/api/train", methods=["POST"])
def train_model_route():
    global model, model_trained

    data = request.json or {}

    tickers = data.get("tickers", [
        "AAPL", "MSFT", "GOOGL", "AMZN", "NVDA", "META", "TSLA",
        "JPM", "GS", "BAC",
        "XOM", "CVX",
        "JNJ", "PFE", "UNH",
        "PG", "KO", "PEP",
        "HD", "WMT", "COST",
        "CRM", "ORCL", "ADBE",
        "CAT", "DE", "BA",
        "NEE", "DUK",
        "BHP.AX", "CBA.AX",
    ])

    try:
        from ml.advanced_features import (
            add_multi_timeframe, detect_market_regime,
            add_advanced_pattern_features, get_enhanced_feature_columns
        )
        from ml.features import create_labels

        all_X, all_y = [], []

        for i, ticker in enumerate(tickers):
            print(f"  [{i+1}/{len(tickers)}] Preparing {ticker}...")
            df = fetch_single(ticker, period="2y")
            if df.empty or len(df) < 100:
                continue

            df = apply_all_indicators(df)

            try:
                df = add_multi_timeframe(df, ticker)
            except:
                df["Weekly_Trend"] = 0
                df["Weekly_RSI"] = 50.0
                df["MTF_Aligned"] = 0

            try:
                df = detect_market_regime(df)
            except:
                df["Regime_Score"] = 0
                df["ADX"] = 25.0

            df = add_advanced_pattern_features(df)
            df = engineer_features(df)
            df = create_labels(df)

            feature_cols = get_enhanced_feature_columns()
            available = [c for c in feature_cols if c in df.columns]

            if "Label" not in df.columns:
                continue

            subset = df[available + ["Label"]].dropna()
            if len(subset) < 30:
                continue

            X = subset[available]
            y = subset["Label"]
            all_X.append(X)
            all_y.append(y)

        if not all_X:
            return json_response({"error": "No training data"}, 400)

        X_combined = pd.concat(all_X, ignore_index=True)
        y_combined = pd.concat(all_y, ignore_index=True)
        print(f"\n  Combined: {len(X_combined)} samples, {X_combined.shape[1]} features")

        model = SwingEdgeModel()
        stats = model.train(X_combined, y_combined)
        model.save()
        model_trained = True

        return json_response({"status": "trained", "stats": stats})

    except Exception as e:
        import traceback
        traceback.print_exc()
        return json_response({"error": str(e)}, 500)

@app.route("/api/scan/best", methods=["POST"])
def scan_best():
    """Find the single best trade setup across all markets."""
    data = request.json or {}
    account_size = float(data.get("account_size", 10000))

    # Expanded universe — 150+ stocks
    from config.tickers import SP500, ASX200
    tickers = list(set(SP500 + ASX200))  # Deduplicated

    start = time.time()
    candidates = []

    import concurrent.futures

    def analyze_ticker(ticker):
        """Analyze a single ticker — runs in parallel."""
        try:
            df = fetch_single(ticker, period="6mo")
            if df.empty or len(df) < 50:
                return None

            df = apply_all_indicators(df)

            try:
                from ml.advanced_features import (
                    add_multi_timeframe, detect_market_regime,
                    calculate_relative_strength, add_advanced_pattern_features
                )
                df = add_multi_timeframe(df, ticker)
                df = detect_market_regime(df)
                df = add_advanced_pattern_features(df)
                rs_data = calculate_relative_strength(ticker)
            except:
                rs_data = {"rs_score": 0, "rs_rank": "N/A"}

            confluence = score_setup(df)
            score = confluence["score"]
            verdict = confluence["verdict"]

            if score < -10 and verdict not in ("STRONG_BUY", "BUY", "LEAN_BULLISH"):
                return None

            trade = calculate_entry_exit(df, confluence)

            ml_prob = 0.5
            if model and model.is_trained:
                df_feat = engineer_features(df)
                try:
                    from ml.advanced_features import get_enhanced_feature_columns
                    feature_cols = get_enhanced_feature_columns()
                except:
                    feature_cols = get_feature_columns()
                available = [c for c in feature_cols if c in df_feat.columns]
                latest = df_feat[available].tail(1).fillna(0)
                ml_res = model.predict(latest)
                ml_prob = ml_res["probability"]

            # Sector bias
            sector_bonus = 0
            try:
                from indicators.sectors import get_sector_bias
                sb = get_sector_bias(ticker)
                sector_bonus = sb.get("score_adjustment", 0)
            except:
                pass

            regime_bonus = 0.1 if "Regime" in df.columns and str(df["Regime"].iloc[-1]) == "BULL" else -0.05 if "Regime" in df.columns and str(df["Regime"].iloc[-1]) == "BEAR" else 0
            mtf_bonus = 0.15 if "MTF_Aligned" in df.columns and int(df["MTF_Aligned"].iloc[-1]) > 0 else 0
            rs_bonus = min(0.1, float(rs_data.get("rs_score", 0)) / 100)
            rr_bonus = 0
            if trade.get("targets") and len(trade["targets"]) > 0:
                best_rr = max(t.get("rr_ratio", 0) for t in trade["targets"])
                rr_bonus = min(0.1, best_rr / 50)

            pattern_found = False
            if "Pattern" in df.columns:
                p = str(df["Pattern"].iloc[-1])
                ps = float(df["Pattern_Signal"].iloc[-1]) if "Pattern_Signal" in df.columns else 0
                pattern_found = (p != "NONE" and ps > 0)

            composite = (
                score * 0.30 +
                ml_prob * 100 * 0.25 +
                confluence.get("bullish_signals", 0) * 8 * 0.10 +
                (regime_bonus + mtf_bonus + rs_bonus + rr_bonus + sector_bonus) * 100 * 0.25 +
                (1 if pattern_found else 0) * 5 * 0.10
            )

            reasons = _build_reasons(df, confluence, trade, rs_data, ml_prob)

            return {
                "ticker": ticker,
                "price": round(float(df["Close"].iloc[-1]), 2),
                "composite": round(composite, 2),
                "confluence_score": score,
                "ml_probability": round(ml_prob, 3),
                "verdict": verdict,
                "trend": confluence.get("trend", "UNKNOWN"),
                "regime": str(df["Regime"].iloc[-1]) if "Regime" in df.columns else "UNKNOWN",
                "weekly_trend": int(df["Weekly_Trend"].iloc[-1]) if "Weekly_Trend" in df.columns else 0,
                "mtf_aligned": int(df["MTF_Aligned"].iloc[-1]) if "MTF_Aligned" in df.columns else 0,
                "adx": round(float(df["ADX"].iloc[-1]), 1) if "ADX" in df.columns and not _isnan(df["ADX"].iloc[-1]) else 0,
                "relative_strength": rs_data,
                "bullish": int(confluence.get("bullish_signals", 0)),
                "bearish": int(confluence.get("bearish_signals", 0)),
                "trade": trade,
                "raw_signals": confluence.get("raw_signals", {}),
                "details": confluence.get("details", []),
                "reasons": reasons,
                "indicators": confluence.get("indicators", {}),
            }

        except Exception as e:
            return None

    # Parallel scan
    print(f"  Scanning {len(tickers)} stocks in parallel...")
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as executor:
        futures = {executor.submit(analyze_ticker, t): t for t in tickers}
        for future in concurrent.futures.as_completed(futures):
            result = future.result()
            if result is not None:
                candidates.append(result)
                ticker_name = result["ticker"]
                emoji = "🟢" if result["composite"] >= 40 else "🟡" if result["composite"] >= 10 else "🔴"
                print(f"    {emoji} {ticker_name}: {result['composite']:.1f}")

    candidates.sort(key=lambda x: x["composite"], reverse=True)
    elapsed = time.time() - start

    # Log scan to database
    try:
        from data.database import scan_log
        scan_log(
            scan_type="best",
            stocks_scanned=len(tickers),
            actionable=len(candidates),
            best_ticker=best["ticker"] if candidates else "",
            best_score=best["composite"] if candidates else 0,
            elapsed=elapsed,
        )
    except:
        pass

    if not candidates:
        return json_response({
            "found": False,
            "message": "No actionable setups found across all markets right now. The market may be in a difficult phase — patience is an edge.",
            "scanned": len(tickers),
            "elapsed": round(elapsed, 2),
        })

    best = candidates[0]
    runners_up = candidates[1:4]

    return json_response({
        "found": True,
        "best": best,
        "runners_up": runners_up,
        "scanned": len(tickers),
        "actionable": len(candidates),
        "elapsed": round(elapsed, 2),
    })


def _build_reasons(df, confluence, trade, rs_data, ml_prob):
    """Build specific, actionable reasoning for why this is a good setup."""
    reasons = []
    latest = df.iloc[-1]
    signals = confluence.get("raw_signals", {})

    # Trend
    trend = confluence.get("trend", "")
    if "UP" in trend:
        slope = latest.get("EMA50_Slope", 0)
        reasons.append({
            "category": "Trend",
            "signal": "bullish",
            "text": f"Stock is in a {trend.lower().replace('_',' ')} — price is above all key moving averages. EMA50 slope is {float(slope):.2f}%, confirming upward momentum.",
            "weight": "high"
        })
    elif "DOWN" in trend:
        reasons.append({
            "category": "Trend",
            "signal": "bearish",
            "text": f"Stock is in a {trend.lower().replace('_',' ')} — price below key moving averages. However, other signals suggest a potential reversal.",
            "weight": "caution"
        })

    # RSI
    rsi = float(latest.get("RSI", 50))
    if rsi < 35:
        reasons.append({"category": "Momentum", "signal": "bullish", "text": f"RSI at {rsi:.1f} — deeply oversold. Historically, stocks bounce from these levels within 5-10 days.", "weight": "high"})
    elif rsi < 45:
        reasons.append({"category": "Momentum", "signal": "bullish", "text": f"RSI at {rsi:.1f} — approaching oversold territory. Good risk/reward for entry.", "weight": "medium"})

    # MACD
    macd_cross = int(latest.get("MACD_Cross", 0))
    if macd_cross == 1:
        reasons.append({"category": "Momentum", "signal": "bullish", "text": "MACD just crossed bullish — this is one of the strongest short-term buy signals in technical analysis.", "weight": "high"})

    # Bollinger
    bb_pctb = float(latest.get("BB_PctB", 0.5))
    squeeze = bool(latest.get("Squeeze", False))
    squeeze_fire = bool(latest.get("Squeeze_Fire", False))
    if squeeze_fire:
        reasons.append({"category": "Volatility", "signal": "bullish", "text": "Bollinger/Keltner squeeze just fired — volatility was compressed and is now expanding. This often leads to a strong directional move.", "weight": "high"})
    elif squeeze:
        reasons.append({"category": "Volatility", "signal": "bullish", "text": "Volatility squeeze is active — price is coiling tightly. A breakout is building.", "weight": "medium"})
    elif bb_pctb < 0.15:
        reasons.append({"category": "Volatility", "signal": "bullish", "text": f"Price near lower Bollinger Band (%B: {bb_pctb:.2f}) — statistically likely to mean-revert upward.", "weight": "medium"})

    # Volume
    vol_ratio = float(latest.get("Vol_Ratio", 1)) if not _isnan(latest.get("Vol_Ratio", 1)) else 1
    if vol_ratio > 1.5:
        reasons.append({"category": "Volume", "signal": "bullish", "text": f"Volume surge at {vol_ratio:.1f}x average — institutional interest is picking up.", "weight": "high"})

    # Support/Resistance
    levels_sig = signals.get("support_resistance", 0)
    if levels_sig > 0.5:
        reasons.append({"category": "Levels", "signal": "bullish", "text": "Price is sitting near a strong support level — historically prices bounce from here.", "weight": "high"})

    # Fibonacci
    fib_sig = signals.get("fib_confluence", 0)
    if fib_sig > 0.5:
        reasons.append({"category": "Levels", "signal": "bullish", "text": "Price aligns with a key Fibonacci retracement level — this adds confluence to the support zone.", "weight": "medium"})

    # Multi-timeframe
    mtf = int(latest.get("MTF_Aligned", 0)) if "MTF_Aligned" in df.columns else 0
    if mtf > 0:
        reasons.append({"category": "Multi-TF", "signal": "bullish", "text": "Daily AND weekly trends are both bullish — this is the highest conviction setup type.", "weight": "high"})

    # Regime
    regime = str(latest.get("Regime", "")) if "Regime" in df.columns else ""
    if regime == "BULL":
        reasons.append({"category": "Regime", "signal": "bullish", "text": "Market regime is bullish (price above 200 EMA, ADX confirming trend). Swing longs have the highest win rate in this environment.", "weight": "medium"})

    # Relative strength
    rs_score = float(rs_data.get("rs_score", 0))
    if rs_score > 5:
        reasons.append({"category": "Relative Str", "signal": "bullish", "text": f"Outperforming SPY by {rs_score:.1f}% — relative strength confirms institutional rotation into this stock.", "weight": "medium"})

    # ML
    if ml_prob >= 0.65:
        reasons.append({"category": "ML Model", "signal": "bullish", "text": f"ML model gives {ml_prob:.0%} win probability — similar historical setups have been profitable.", "weight": "high"})
    elif ml_prob >= 0.5:
        reasons.append({"category": "ML Model", "signal": "neutral", "text": f"ML model gives {ml_prob:.0%} win probability — moderate confidence.", "weight": "medium"})

    # Candlestick pattern
    pattern = str(latest.get("Pattern", "NONE")) if "Pattern" in df.columns else "NONE"
    pattern_sig = float(latest.get("Pattern_Signal", 0)) if "Pattern" in df.columns else 0
    if pattern != "NONE" and pattern_sig > 0:
        pattern_descriptions = {
            "HAMMER": "Hammer candle detected — classic bullish reversal at support.",
            "BULL_ENGULFING": "Bullish engulfing pattern — buyers overwhelmed sellers in one candle.",
            "MORNING_STAR": "Morning star pattern — one of the most reliable 3-candle bullish reversals.",
            "THREE_WHITE_SOLDIERS": "Three white soldiers — sustained buying over 3 consecutive candles.",
            "DRAGONFLY_DOJI": "Dragonfly doji — strong rejection of lower prices, buyers in control.",
            "PIERCING_LINE": "Piercing line — buyers reclaimed over half of the prior loss.",
            "INV_HAMMER": "Inverted hammer — buyers testing higher prices after a decline.",
        }
        desc = pattern_descriptions.get(pattern, f"{pattern.replace('_',' ').title()} pattern detected.")
        reasons.append({"category": "Candlestick", "signal": "bullish", "text": desc, "weight": "high"})
    elif pattern != "NONE" and pattern_sig < 0:
        reasons.append({"category": "Candlestick", "signal": "bearish", "text": f"Bearish {pattern.replace('_',' ').lower()} pattern — caution.", "weight": "caution"})

    # Sector rotation
    try:
        from indicators.sectors import get_sector_bias, analyze_sector_rotation
        from data.cache import DataCache
        # Use cached rotation data
        rotation_cache = DataCache(default_ttl=600)
        cached_rotation = rotation_cache.get("sector_rotation")
        if cached_rotation is None:
            cached_rotation = analyze_sector_rotation()
            rotation_cache.set("sector_rotation", cached_rotation)

        sector_bias = get_sector_bias(df["Ticker"].iloc[-1] if "Ticker" in df.columns else "", cached_rotation)
        if sector_bias["bias"] == "FAVORABLE":
            reasons.append({"category": "Sector", "signal": "bullish", "text": sector_bias["detail"], "weight": "medium"})
        elif sector_bias["bias"] == "UNFAVORABLE":
            reasons.append({"category": "Sector", "signal": "bearish", "text": sector_bias["detail"], "weight": "caution"})
    except Exception as se:
        pass
    
    # Risk/Reward
    if trade.get("targets") and len(trade["targets"]) >= 2:
        t2 = trade["targets"][1]
        rr = t2.get("rr_ratio", 0)
        if rr >= 3:
            reasons.append({"category": "Risk/Reward", "signal": "bullish", "text": f"Risk/reward ratio of {rr}:1 to T2 — risking $1 to potentially make ${rr}. Professional traders look for 2.5:1 minimum.", "weight": "high"})
    # Earnings warning
    try:
        from indicators.earnings import check_earnings
        earnings = check_earnings(df["Ticker"].iloc[-1] if "Ticker" in df.columns else "")
        if earnings.get("risk") == "DANGER":
            reasons.append({"category": "Earnings", "signal": "bearish", "text": earnings["detail"], "weight": "caution"})
        elif earnings.get("risk") == "HIGH":
            reasons.append({"category": "Earnings", "signal": "bearish", "text": earnings["detail"], "weight": "caution"})
    except:
        pass

    # Options flow
    try:
        from indicators.options_flow import analyze_options_flow
        options = analyze_options_flow(df["Ticker"].iloc[-1] if "Ticker" in df.columns else "")
        if options.get("signal", 0) > 0.3:
            reasons.append({"category": "Options", "signal": "bullish", "text": options["detail"], "weight": "medium"})
        elif options.get("signal", 0) < -0.3:
            reasons.append({"category": "Options", "signal": "bearish", "text": options["detail"], "weight": "caution"})
    except:
        pass

    # News sentiment
    try:
        from indicators.news_sentiment import analyze_news_sentiment
        news = analyze_news_sentiment(df["Ticker"].iloc[-1] if "Ticker" in df.columns else "")
        if news.get("signal", 0) > 0.2:
            reasons.append({"category": "News", "signal": "bullish", "text": news["detail"], "weight": "medium"})
        elif news.get("signal", 0) < -0.2:
            reasons.append({"category": "News", "signal": "bearish", "text": news["detail"], "weight": "caution"})
    except:
        pass

    return reasons

@app.route("/api/sectors", methods=["GET"])
def get_sectors():
    """Get current sector rotation analysis."""
    try:
        from indicators.sectors import analyze_sector_rotation
        rotation = analyze_sector_rotation()
        return json_response(rotation)
    except Exception as e:
        return json_response({"error": str(e)}, 500)

@app.route("/api/walkforward", methods=["POST"])
def run_walk_forward():
    from ml.walk_forward import walk_forward_test
    data = request.json or {}
    tickers = data.get("tickers", [
        "AAPL", "MSFT", "GOOGL", "AMZN", "NVDA",
        "JPM", "XOM", "JNJ", "PG", "HD",
    ])
    result = walk_forward_test(tickers, train_months=12, test_months=3, n_walks=4)
    return json_response(result)

@app.route("/api/news/<ticker>")
def get_news(ticker):
    from indicators.news_sentiment import analyze_news_sentiment
    return json_response(analyze_news_sentiment(ticker.upper()))

@app.route("/api/portfolio", methods=["GET"])
def get_portfolio():
    """Get current portfolio positions."""
    from signals.portfolio import PortfolioRisk
    return json_response({
        "positions": PortfolioRisk.get_positions(),
        "count": len(PortfolioRisk.get_positions()),
    })


@app.route("/api/portfolio/add", methods=["POST"])
def add_to_portfolio():
    """Add a position to portfolio tracking."""
    from signals.portfolio import PortfolioRisk
    data = request.json or {}
    ticker = data.get("ticker", "").upper()
    entry = float(data.get("entry", 0))
    shares = int(data.get("shares", 0))
    stop = float(data.get("stop", 0))
    account_size = float(data.get("account_size", 10000))

    if not ticker or not entry or not shares:
        return json_response({"error": "Missing ticker, entry, or shares"}, 400)

    check = PortfolioRisk.check_new_trade(ticker, entry, shares, account_size)

    if check["approved"]:
        PortfolioRisk.add_position(ticker, entry, check["adjusted_shares"], stop)

    return json_response(check)


@app.route("/api/portfolio/remove", methods=["POST"])
def remove_from_portfolio():
    """Remove a position from portfolio tracking."""
    from signals.portfolio import PortfolioRisk
    data = request.json or {}
    ticker = data.get("ticker", "").upper()
    PortfolioRisk.remove_position(ticker)
    return json_response({"removed": ticker, "positions": PortfolioRisk.get_positions()})


@app.route("/api/portfolio/clear", methods=["POST"])
def clear_portfolio():
    """Clear all portfolio positions."""
    from signals.portfolio import PortfolioRisk
    PortfolioRisk.clear()
    return json_response({"cleared": True})

@app.route("/api/earnings/<ticker>")
def get_earnings(ticker):
    from indicators.earnings import check_earnings
    return json_response(check_earnings(ticker.upper()))


@app.route("/api/options/<ticker>")
def get_options(ticker):
    from indicators.options_flow import analyze_options_flow
    return json_response(analyze_options_flow(ticker.upper()))


@app.route("/api/correlation", methods=["POST"])
def check_correlation():
    from signals.correlation import check_portfolio_correlation
    data = request.json or {}
    new_ticker = data.get("ticker", "").upper()
    existing = data.get("existing", [])
    return json_response(check_portfolio_correlation(new_ticker, existing))


@app.route("/api/tracker/log", methods=["POST"])
def log_trade():
    from signals.tracker import TradeTracker
    data = request.json or {}
    result = TradeTracker.log_signal(
        ticker=data.get("ticker", ""),
        verdict=data.get("verdict", ""),
        score=data.get("score", 0),
        entry=data.get("entry", 0),
        stop=data.get("stop", 0),
        targets=data.get("targets", []),
        regime=data.get("regime", ""),
        ml_prob=data.get("ml_prob", 0),
    )
    return json_response(result)

@app.route("/api/montecarlo", methods=["POST"])
def run_monte_carlo_endpoint():
    from ml.monte_carlo import run_monte_carlo
    data = request.json or {}
    ticker = data.get("ticker", "").upper()
    days = data.get("days", 20)

    try:
        df = fetch_single(ticker, period="6mo")
        if df.empty:
            return json_response({"error": f"No data for {ticker}"}, 404)

        df = apply_all_indicators(df)

        entry = float(data.get("entry", df["Close"].iloc[-1]))
        stop = float(data.get("stop", entry * 0.95))
        targets = data.get("targets", [])

        if not targets:
            atr = float(df["ATR"].iloc[-1]) if "ATR" in df.columns else entry * 0.02
            targets = [
                {"price": round(entry + atr * 2.5, 2)},
                {"price": round(entry + atr * 4, 2)},
                {"price": round(entry + atr * 5.5, 2)},
            ]

        result = run_monte_carlo(df, entry, stop, targets, days=days)
        return json_response(result)

    except Exception as e:
        import traceback
        traceback.print_exc()
        return json_response({"error": str(e)}, 500)

@app.route("/api/tracker/history")
def get_trade_history():
    from signals.tracker import TradeTracker
    return json_response(TradeTracker.get_history())


@app.route("/api/tracker/close", methods=["POST"])
def close_tracked_trade():
    from signals.tracker import TradeTracker
    data = request.json or {}
    result = TradeTracker.close_trade(
        trade_id=data.get("trade_id", 0),
        exit_price=data.get("exit_price", 0),
        reason=data.get("reason", "MANUAL"),
    )
    return json_response(result)

# ── Watchlist Endpoints ──

@app.route("/api/watchlist", methods=["GET"])
def get_watchlist():
    from data.database import watchlist_get
    return json_response(watchlist_get())


@app.route("/api/watchlist/add", methods=["POST"])
def add_watchlist():
    from data.database import watchlist_add
    data = request.json or {}
    ticker = data.get("ticker", "").upper()
    notes = data.get("notes", "")
    if not ticker:
        return json_response({"error": "No ticker"}, 400)
    return json_response(watchlist_add(ticker, notes))


@app.route("/api/watchlist/remove", methods=["POST"])
def remove_watchlist():
    from data.database import watchlist_remove
    data = request.json or {}
    return json_response(watchlist_remove(data.get("ticker", "")))


@app.route("/api/watchlist/scan", methods=["POST"])
def scan_watchlist():
    """Scan all watchlist tickers and update their status."""
    from data.database import watchlist_get, watchlist_update_scan
    watchlist = watchlist_get()
    if not watchlist:
        return json_response({"error": "Watchlist empty"}, 400)

    tickers = [w["ticker"] for w in watchlist]
    results = []

    for ticker in tickers:
        try:
            df = fetch_single(ticker, period="6mo")
            if df.empty or len(df) < 50:
                continue
            df = apply_all_indicators(df)
            confluence = score_setup(df)
            price = round(float(df["Close"].iloc[-1]), 2)
            watchlist_update_scan(ticker, confluence["score"], confluence["verdict"], price)
            results.append({
                "ticker": ticker, "price": price,
                "score": confluence["score"], "verdict": confluence["verdict"]
            })
        except:
            pass

    return json_response({"updated": len(results), "results": results})


@app.route("/api/watchlist/alerts", methods=["POST"])
def set_watchlist_alerts():
    from data.database import watchlist_set_alerts
    data = request.json or {}
    watchlist_set_alerts(
        data.get("ticker", ""),
        data.get("above"),
        data.get("below")
    )
    return json_response({"set": True})


# ── Trade Tracker Endpoints (DB-backed) ──

@app.route("/api/trades", methods=["GET"])
def get_trades():
    from data.database import trade_get_all, trade_get_stats
    return json_response({"trades": trade_get_all(), "stats": trade_get_stats()})


@app.route("/api/trades/open", methods=["GET"])
def get_open_trades():
    from data.database import trade_get_open
    return json_response(trade_get_open())


@app.route("/api/trades/log", methods=["POST"])
def log_db_trade():
    from data.database import trade_log
    data = request.json or {}
    return json_response(trade_log(
        ticker=data.get("ticker", ""),
        verdict=data.get("verdict", ""),
        score=data.get("score", 0),
        entry=data.get("entry", 0),
        stop=data.get("stop", 0),
        targets=data.get("targets", []),
        shares=data.get("shares", 0),
        regime=data.get("regime", ""),
        ml_prob=data.get("ml_prob", 0),
    ))


@app.route("/api/trades/close", methods=["POST"])
def close_db_trade():
    from data.database import trade_close
    data = request.json or {}
    return json_response(trade_close(
        trade_id=data.get("trade_id", 0),
        exit_price=data.get("exit_price", 0),
        reason=data.get("reason", "MANUAL"),
    ))


@app.route("/api/trades/stats", methods=["GET"])
def get_trade_stats():
    from data.database import trade_get_stats
    return json_response(trade_get_stats())


# ── Scan History ──

@app.route("/api/history", methods=["GET"])
def get_scan_history():
    from data.database import scan_get_history
    return json_response(scan_get_history())


# ── Export ──

@app.route("/api/export/trades", methods=["GET"])
def export_trades_csv():
    from data.database import trade_get_all
    import csv
    import io

    trades = trade_get_all()
    if not trades:
        return json_response({"error": "No trades to export"}, 400)

    output = io.StringIO()
    writer = csv.DictWriter(output, fieldnames=trades[0].keys())
    writer.writeheader()
    writer.writerows(trades)

    return Response(
        output.getvalue(),
        mimetype="text/csv",
        headers={"Content-Disposition": "attachment;filename=swingedge_trades.csv"}
    )


@app.route("/api/export/scan", methods=["POST"])
def export_scan_csv():
    """Export current scan results as CSV."""
    import csv
    import io

    data = request.json or {}
    results = data.get("results", [])

    if not results:
        return json_response({"error": "No results to export"}, 400)

    fields = ["ticker", "price", "trend", "confluence_score", "combined_score",
              "verdict", "bullish", "bearish", "entry", "stop_loss", "risk_pct"]

    output = io.StringIO()
    writer = csv.DictWriter(output, fieldnames=fields, extrasaction="ignore")
    writer.writeheader()
    writer.writerows(results)

    return Response(
        output.getvalue(),
        mimetype="text/csv",
        headers={"Content-Disposition": "attachment;filename=swingedge_scan.csv"}
    )

@app.route("/api/backtest", methods=["POST"])
def run_backtest():
    data = request.json or {}
    ticker = data.get("ticker", "AAPL").upper()
    period = data.get("period", "2y")
    min_score = data.get("min_score", 15.0)

    try:
        df = fetch_single(ticker, period=period)
        if df.empty:
            return json_response({"error": f"No data for {ticker}"}, 404)

        result = backtest_stock(df, min_score=min_score)
        result["ticker"] = ticker
        return json_response(result)

    except Exception as e:
        return json_response({"error": str(e)}, 500)


@app.route("/api/price/<ticker>")
def get_price(ticker):
    return json_response(get_current_price(ticker.upper()))


def _isnan(val):
    try:
        return math.isnan(float(val))
    except (TypeError, ValueError):
        return False


def _combine(confluence_score, ml_prob):
    ml_score = (float(ml_prob) - 0.5) * 100
    return round((float(confluence_score) * 0.6) + (ml_score * 0.4), 1)


def load_saved_model():
    global model, model_trained
    model = SwingEdgeModel()
    if model.load():
        model_trained = True
        print("  ML model loaded from disk.")
    else:
        print("  No saved ML model found. Train via /api/train or the UI.")


if __name__ == "__main__":
    import os
    print("\n  SwingEdge Server Starting...")
    load_saved_model()
    port = int(os.environ.get("PORT", 5000))
    if port == 5000:
        print("  Open http://localhost:5000 in your browser\n")
    app.run(host="0.0.0.0", port=port, debug=False)