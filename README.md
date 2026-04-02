# SwingEdge — AI-Powered Swing Trade Scanner

![Python](https://img.shields.io/badge/Python-3.10+-blue)
![Flask](https://img.shields.io/badge/Flask-API-green)
![ML](https://img.shields.io/badge/ML-scikit--learn-orange)
![Accuracy](https://img.shields.io/badge/ML_Accuracy-73.2%25-brightgreen)
![Stocks](https://img.shields.io/badge/Universe-235_Stocks-purple)
![Status](https://img.shields.io/badge/Status-Active-brightgreen)

SwingEdge is an AI-powered swing trade analysis platform that scans 235+ stocks across S&P 500 and ASX 200, combines 12 independent analysis dimensions with machine learning, and surfaces the highest-probability trade setups with specific entry/exit points, Monte Carlo probability estimates, and complete trade management plans.

Built as a full-stack Python application with a Flask backend and interactive web frontend.

---

## Screenshots

### One-Click Best Trade Scanner
Scans 235 stocks in parallel and surfaces the #1 setup with detailed reasoning.

### Complete Stock Analysis
Every scan includes plain English summary, buy zone, stop loss, earnings status, options flow, news sentiment, interactive charts, signal breakdown, trade plan, Monte Carlo simulation, and sector rotation data.

### Monte Carlo Simulation
5,000 simulated price paths estimate the probability of hitting each target, expected value per trade, and price distribution — institutional-grade probabilistic analysis.

---

## Features

### Analysis Engine — 12 Signal Dimensions

| Dimension | What It Does |
|-----------|-------------|
| **Trend Detection** | EMA 20/50/200 stack analysis, trend direction, slope strength |
| **Momentum** | RSI, MACD crossovers, Stochastic Oscillator, RSI divergence |
| **Volatility** | Bollinger Bands, ATR, Keltner Channels, squeeze detection |
| **Volume** | On-Balance Volume, volume surge detection, price-volume confirmation |
| **Support/Resistance** | Swing point detection, level clustering, proximity scoring |
| **Fibonacci** | Automatic retracement & extension levels from swing points |
| **Candlestick Patterns** | 13 patterns: hammer, engulfing, morning star, doji, three white soldiers, etc. |
| **Options Flow** | Put/call ratio analysis, unusual volume detection |
| **Earnings Calendar** | Flags stocks with upcoming earnings to prevent event risk |
| **News Sentiment** | Headline sentiment analysis from Yahoo Finance news feed |
| **Multi-Timeframe** | Daily + weekly trend alignment for highest conviction setups |
| **Market Regime** | Bull/Bear/Range classification using EMA200 slope + ADX |

### Machine Learning

- **Ensemble Model** — Random Forest (300 trees) + Gradient Boosting (200 trees) voting classifier
- **41 Features** — Technical indicators, candlestick patterns, multi-timeframe, regime, advanced patterns
- **73%+ Accuracy** — Validated across multiple time periods with walk-forward optimization
- **LOW Overfit Risk** — Walk-forward testing confirms 71.9% out-of-sample accuracy across 4 independent windows
- **Win Probability** — Each setup gets a historical pattern-match probability score
- **Adaptive Weights** — Signal weights automatically adjust based on market regime (bull/bear/range) and volatility

### Monte Carlo Simulation

- **5,000 simulated price paths** per stock using geometric Brownian motion
- **Target probability** — % chance of hitting each target before stop loss
- **Expected Value** — mathematical edge per trade (positive = take it, negative = skip it)
- **Price distribution** — 10th/25th/50th/75th/90th percentile price in 20 days
- **Outcome probability** — % profitable vs stopped out vs neutral

### Sector Rotation

- Tracks all 11 GICS sectors via sector ETFs (XLK, XLV, XLF, XLE, etc.)
- Identifies rotation phase: RISK_ON, DEFENSIVE, INFLATIONARY, EARLY_CYCLE
- Applies sector bias to scoring — stocks in hot sectors get boosted, cold sectors get penalized
- Visual sector momentum chart in every scan

### Relative Strength

- Compares stock performance vs SPY across 1-month, 3-month, and 6-month periods
- Weighted composite score (recent performance matters more)
- Ranks: STRONG_OUTPERFORM → OUTPERFORM → INLINE → UNDERPERFORM → STRONG_UNDERPERFORM

### Trade Management

- **Buy Zone** — optimal entry price range based on ATR and support levels
- **3 Tiered Targets** — conservative, base case, and stretch with projected timelines
- **Trailing Stop Rules** — dynamic stop adjustment as price moves in your favor
- **Scaling Plan** — sell 40% at T1, 40% at T2, 20% at T3
- **Exit Conditions** — specific rules for when to exit (bearish patterns, MACD cross, time limit)
- **Risk Rules** — 2% max risk, never move stops lower, reduce after 3 consecutive losses

### Portfolio Risk Management

- Position limits (max 5 open positions)
- Sector concentration limits (max 3 per sector)
- Correlation analysis between stocks
- Total portfolio exposure monitoring
- Account-specific position sizing

### Frontend & UX

- **Interactive Candlestick Charts** — EMA, Bollinger Bands, volume overlays with toggle buttons
- **RSI Chart** — separate panel with overbought/oversold zones
- **Entry/Stop/Target Lines** — toggleable on the chart
- **One-Click Best Trade** — scans 235 stocks in parallel (~50 seconds)
- **Batch Scanning** — scan multiple tickers at once, click any row to drill in
- **Custom Account Size** — all position sizing adjusts to your capital
- **Watchlist** — save tickers, scan all at once, persistent via SQLite
- **Trade History** — log trades, close with P&L, win rate statistics, CSV export
- **Dark Mode** — toggle with persistent preference
- **Plain English Summaries** — "What Should I Do?" section for beginners

---

## Tech Stack

| Layer | Technologies |
|-------|-------------|
| **Backend** | Python 3.10+, Flask, Flask-CORS |
| **Data** | yfinance (Yahoo Finance API) |
| **ML** | scikit-learn (Random Forest, Gradient Boosting, StandardScaler) |
| **Analysis** | pandas, numpy |
| **Database** | SQLite (watchlists, trades, scan history, settings) |
| **Frontend** | Vanilla HTML/CSS/JS, Lightweight Charts (TradingView) |
| **Performance** | In-memory TTL caching, concurrent.futures thread pool (8 workers) |

---

## Project Structure

```
SwingEdge/
├── config/
│   ├── settings.py              # Global parameters (risk, indicators, ML)
│   └── tickers.py               # Stock universes (S&P 500 235+, ASX 200 50)
├── data/
│   ├── fetcher.py               # Yahoo Finance data fetching
│   ├── cache.py                 # In-memory TTL cache
│   └── database.py              # SQLite database (watchlist, trades, history)
├── indicators/
│   ├── trend.py                 # EMA, SMA, trend detection
│   ├── momentum.py              # RSI, MACD, Stochastic, divergence
│   ├── volatility.py            # Bollinger, ATR, Keltner, squeeze
│   ├── volume.py                # OBV, volume profile, surge detection
│   ├── levels.py                # Support/resistance, Fibonacci
│   ├── candlestick.py           # 13 candlestick pattern recognition
│   ├── sectors.py               # Sector rotation analysis (11 sectors)
│   ├── earnings.py              # Earnings calendar awareness
│   ├── options_flow.py          # Put/call ratio, unusual activity
│   └── news_sentiment.py        # News headline sentiment analysis
├── signals/
│   ├── confluence.py            # Weighted signal scoring engine
│   ├── adaptive.py              # Adaptive weights (regime-based)
│   ├── entry_exit.py            # Entry, stop, targets, timelines, buy zone
│   ├── trade_management.py      # Trailing stops, scaling, exit rules
│   ├── portfolio.py             # Portfolio risk management
│   ├── correlation.py           # Cross-stock correlation analysis
│   └── tracker.py               # Trade signal logging
├── ml/
│   ├── features.py              # Feature engineering (24 base features)
│   ├── advanced_features.py     # Multi-TF, regime, patterns (17 advanced)
│   ├── model.py                 # ML ensemble model (train, predict, save/load)
│   ├── backtest.py              # Historical backtesting
│   ├── monte_carlo.py           # Monte Carlo simulation (5000 paths)
│   └── walk_forward.py          # Walk-forward optimization
├── scanner/
│   └── screener.py              # Universe scanner + ranker
├── dashboard/
│   └── generator.py             # Static HTML report generator
├── frontend/
│   └── index.html               # Interactive web UI
├── output/
│   ├── swingedge_model.pkl      # Saved ML model
│   └── swingedge.db             # SQLite database
├── app.py                       # Flask API server (20+ endpoints)
├── main.py                      # CLI entry point
├── requirements.txt             # Dependencies
└── README.md                    # This file
```

---

## Quick Start

### Prerequisites
- Python 3.10 or higher
- pip package manager

### Installation

```bash
# Clone the repo
git clone https://github.com/yourusername/SwingEdge.git
cd SwingEdge

# Create virtual environment
python -m venv .venv

# Activate virtual environment
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### Running the Application

```bash
# Start the web server
python app.py

# Open in browser
# http://localhost:5000
```

### First Steps

1. Click **Train ML Model** (takes 2-3 minutes — trains on 30 stocks, 2 years of data)
2. Click **⚡ Find Best Trade (200+ stocks)** to scan the full universe
3. Or type any ticker and click **Scan** for individual analysis
4. Click **Watchlist** tab to track stocks over time
5. Click **Trade History** tab to log and monitor your trades

### CLI Usage

```bash
# Quick scan (10 stocks, no ML)
python main.py --quick

# Full S&P 500 scan with ML
python main.py --markets sp500

# Custom tickers
python main.py --custom AAPL NVDA TSLA BHP.AX JNJ

# Backtest strategy
python main.py --backtest --custom AAPL MSFT GOOGL NVDA JPM

# Custom account size
python main.py --quick --account 50000
```

---

## API Endpoints

### Scanning
| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/api/scan/single` | Scan a single ticker |
| POST | `/api/scan/batch` | Scan multiple tickers |
| POST | `/api/scan/best` | Find best trade across 235 stocks |

### Data
| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/api/price/<ticker>` | Quick price lookup |
| GET | `/api/earnings/<ticker>` | Earnings calendar check |
| GET | `/api/options/<ticker>` | Options flow analysis |
| GET | `/api/news/<ticker>` | News sentiment analysis |
| GET | `/api/sectors` | Sector rotation data |
| POST | `/api/correlation` | Portfolio correlation check |
| POST | `/api/montecarlo` | Monte Carlo simulation |

### ML
| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/api/train` | Train ML model on 30 stocks |
| POST | `/api/walkforward` | Walk-forward validation |

### Watchlist
| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/api/watchlist` | Get watchlist |
| POST | `/api/watchlist/add` | Add ticker |
| POST | `/api/watchlist/remove` | Remove ticker |
| POST | `/api/watchlist/scan` | Scan all watchlist tickers |

### Trades
| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/api/trades` | Get all trades with stats |
| POST | `/api/trades/log` | Log a new trade |
| POST | `/api/trades/close` | Close a trade |
| GET | `/api/trades/stats` | Performance statistics |
| GET | `/api/export/trades` | Export trades as CSV |

---

## Performance

### Backtest Results (2 years, 101 trades)

| Metric | Value |
|--------|-------|
| Win Rate | 44.6% |
| Avg Win | +4.72% |
| Avg Loss | -3.21% |
| Profit Factor | 1.15 |
| Total Return | +24.44% |
| Max Drawdown | -20.5% |

### ML Model Performance

| Metric | Value |
|--------|-------|
| Accuracy | 73.2% |
| Cross-Validation | 71.9% (±3.3%) |
| Features | 41 |
| Training Stocks | 30 |
| Walk-Forward Validated | Yes (LOW overfit risk) |

### Scanner Performance

| Metric | Value |
|--------|-------|
| Stocks Scanned | 235 |
| Scan Time | ~50 seconds |
| Parallel Threads | 8 |
| Cache TTL | 5 minutes |

---

## How It Works

### Signal Flow

```
Raw Price Data (Yahoo Finance)
    ↓
Technical Indicators (8 categories)
    ↓
Candlestick Pattern Recognition (13 patterns)
    ↓
Multi-Timeframe Alignment (daily + weekly)
    ↓
Market Regime Detection (bull/bear/range)
    ↓
Adaptive Weight Selection (regime-specific)
    ↓
Confluence Scoring (-100 to +100)
    ↓
ML Ensemble Prediction (win probability)
    ↓
Monte Carlo Simulation (5000 paths)
    ↓
Entry/Exit Calculation (buy zone, stops, 3 targets)
    ↓
Trade Plan Generation (entry/manage/exit/risk rules)
    ↓
Sector Rotation + Relative Strength + Earnings + Options + News
    ↓
Final Verdict with Complete Analysis
```

### Adaptive Weights

Signal weights automatically adjust based on market conditions:

| Signal | Bull Market | Bear Market | Range Market |
|--------|-----------|-----------|-------------|
| Trend | 2.0 (high) | 1.0 (reduced) | 0.5 (low) |
| RSI | 0.8 | 1.5 (high) | 1.5 (high) |
| MACD | 1.3 | 1.5 | 0.8 |
| Bollinger | 0.8 | 1.3 | 1.8 (high) |
| Volume | 1.0 | 1.5 (high) | 1.0 |
| Support/Resistance | 1.2 | 1.8 (high) | 2.0 (high) |
| Candlestick | 0.9 | 1.3 | 1.2 |

---

## Dependencies

```
yfinance>=0.2.36
pandas>=2.0.0
numpy>=1.24.0
scikit-learn>=1.3.0
ta>=0.11.0
flask>=3.0.0
flask-cors>=4.0.0
```

---

## Disclaimer

SwingEdge is for **educational and research purposes only**. It does not constitute financial advice, and should not be used as the sole basis for any investment decision.

- All trading involves substantial risk of loss
- Past performance does not guarantee future results
- The ML model's accuracy is based on historical data and may not predict future outcomes
- Monte Carlo simulations are probabilistic estimates, not guarantees
- Always do your own research and consult a licensed financial advisor before trading
- Never risk money you cannot afford to lose

---

## License

MIT

---

## Acknowledgements

- [yfinance](https://github.com/ranaroussi/yfinance) — Yahoo Finance data
- [scikit-learn](https://scikit-learn.org/) — Machine learning
- [Lightweight Charts](https://github.com/nickovchinnikov/lightweight-charts) — TradingView charting
- [Flask](https://flask.palletsprojects.com/) — Web framework