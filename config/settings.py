"""
SwingEdge — Global Configuration
All tunable parameters live here.
"""

# ──────────────────────────────────────────────
# RISK MANAGEMENT
# ──────────────────────────────────────────────
RISK_REWARD_RATIO = 2.5          # Balanced: 2.5:1 reward-to-risk
MAX_RISK_PER_TRADE = 0.02        # Risk 2% of account per trade
DEFAULT_ACCOUNT_SIZE = 10000     # Default account size in USD

# ──────────────────────────────────────────────
# TIMEFRAMES
# ──────────────────────────────────────────────
SWING_LOOKBACK_DAYS = 120        # How far back to pull daily data
INTRADAY_INTERVAL = "1d"         # Daily candles for swing trading
TREND_PERIOD = "6mo"             # Period for trend analysis

# ──────────────────────────────────────────────
# INDICATOR PARAMETERS
# ──────────────────────────────────────────────
EMA_FAST = 20
EMA_MID = 50
EMA_SLOW = 200

RSI_PERIOD = 14
RSI_OVERSOLD = 35                # Below this = oversold (buy zone)
RSI_OVERBOUGHT = 65              # Above this = overbought (sell zone)

MACD_FAST = 12
MACD_SLOW = 26
MACD_SIGNAL = 9

BOLLINGER_PERIOD = 20
BOLLINGER_STD = 2.0

ATR_PERIOD = 14
ATR_MULTIPLIER_STOP = 1.5       # Stop-loss = entry - (ATR * this)
ATR_MULTIPLIER_TARGET = 2.5     # Target = entry + (ATR * this)

VOLUME_AVG_PERIOD = 20           # Volume moving average period
VOLUME_SURGE_THRESHOLD = 1.5    # 1.5x avg volume = surge

# ──────────────────────────────────────────────
# FIBONACCI LEVELS
# ──────────────────────────────────────────────
FIB_RETRACEMENT = [0.236, 0.382, 0.5, 0.618, 0.786]
FIB_EXTENSION = [1.0, 1.272, 1.618, 2.0]

# ──────────────────────────────────────────────
# CONFLUENCE SCORING
# ──────────────────────────────────────────────
MIN_CONFLUENCE_SCORE = 4         # Minimum signals needed (out of 7)
SIGNAL_WEIGHTS = {
    "trend_alignment": 1.5,      # Trend is king — weighted higher
    "rsi_signal": 1.0,
    "macd_signal": 1.0,
    "bollinger_signal": 1.0,
    "volume_confirmation": 1.2,  # Volume matters — slightly weighted
    "support_resistance": 1.3,   # Key levels — slightly weighted
    "fib_confluence": 1.0,
    "candlestick_pattern": 1.1,  # Patterns are meaningful — slightly weighted
}

# ──────────────────────────────────────────────
# ML MODEL
# ──────────────────────────────────────────────
ML_TRAINING_PERIOD = "2y"        # Train on 2 years of history
ML_MIN_CONFIDENCE = 0.60         # Minimum model confidence to flag setup
ML_TEST_SPLIT = 0.2              # 80/20 train/test split

# ──────────────────────────────────────────────
# SCANNER
# ──────────────────────────────────────────────
TOP_N_RESULTS = 5                # Show top 5 setups
SCAN_BATCH_SIZE = 50             # Process tickers in batches (API friendly)