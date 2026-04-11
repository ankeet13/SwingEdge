"""
SwingEdge — Global Configuration
OPTIMIZED based on 3-year backtest across 20 stocks.
"""

# ──────────────────────────────────────────────
# RISK MANAGEMENT
# ──────────────────────────────────────────────
RISK_REWARD_RATIO = 1.67          # 2.5 target / 1.5 stop = 1.67:1
MAX_RISK_PER_TRADE = 0.02        # Risk 2% of account per trade
DEFAULT_ACCOUNT_SIZE = 10000

# ──────────────────────────────────────────────
# TIMEFRAMES (OPTIMIZED)
# ──────────────────────────────────────────────
SWING_LOOKBACK_DAYS = 120
SWING_HOLD_DAYS = 15             # OPTIMIZED: 15 days (was 10)
INTRADAY_INTERVAL = "1d"
TREND_PERIOD = "6mo"

# ──────────────────────────────────────────────
# INDICATOR PARAMETERS
# ──────────────────────────────────────────────
EMA_FAST = 20
EMA_MID = 50
EMA_SLOW = 200

RSI_PERIOD = 14
RSI_OVERSOLD = 35                # OPTIMIZED: 35 (sweet spot lower bound)
RSI_OVERBOUGHT = 50              # OPTIMIZED: 50 (was 65 — tighter ceiling)

MACD_FAST = 12
MACD_SLOW = 26
MACD_SIGNAL = 9

BOLLINGER_PERIOD = 20
BOLLINGER_STD = 2.0

ATR_PERIOD = 14
ATR_MULTIPLIER_STOP = 2.0
ATR_MULTIPLIER_TARGET = 2.5
SWING_HOLD_DAYS = 20
BOLLINGER_PERIOD = 20
BOLLINGER_STD = 2.0

VOLUME_AVG_PERIOD = 20
VOLUME_SURGE_THRESHOLD = 1.5

# ──────────────────────────────────────────────
# FIBONACCI LEVELS
# ──────────────────────────────────────────────
FIB_RETRACEMENT = [0.236, 0.382, 0.5, 0.618, 0.786]
FIB_EXTENSION = [1.0, 1.272, 1.618, 2.0]

# ──────────────────────────────────────────────
# CONFLUENCE SCORING (OPTIMIZED WEIGHTS)
# Based on backtest: Higher Lows is the #1 signal
# MACD hist rising and volume actually HURT — reduced
# ──────────────────────────────────────────────
MIN_CONFLUENCE_SCORE = 4
SIGNAL_WEIGHTS = {
    "trend_alignment": 1.5,
    "rsi_signal": 1.2,           # INCREASED: RSI 35-50 is key
    "macd_signal": 0.7,          # DECREASED: MACD hist hurts performance
    "bollinger_signal": 0.8,     # DECREASED: BB below 0.5 hurts
    "volume_confirmation": 0.6,  # DECREASED: volume filter hurts
    "support_resistance": 1.5,   # INCREASED: higher lows = support
    "fib_confluence": 1.0,
    "candlestick_pattern": 1.1,
    "higher_lows": 2.0,          # NEW: #1 signal from optimizer
}

# ──────────────────────────────────────────────
# ML MODEL
# ──────────────────────────────────────────────
ML_TRAINING_PERIOD = "2y"
ML_MIN_CONFIDENCE = 0.60
ML_TEST_SPLIT = 0.2

# ──────────────────────────────────────────────
# SCANNER
# ──────────────────────────────────────────────
TOP_N_RESULTS = 5
SCAN_BATCH_SIZE = 50

# ──────────────────────────────────────────────
# QUALITY FILTERS (NEW — from optimizer)
# ──────────────────────────────────────────────
REQUIRE_HIGHER_LOWS = True       # The #1 edge signal
MAX_ATR_PCT = 2.5                # Low volatility setups win more
RSI_ENTRY_LOW = 35               # Optimal RSI entry zone
RSI_ENTRY_HIGH = 50              # Don't enter above 50
MIN_EMA50_SLOPE = 0.0            # Trend must be rising