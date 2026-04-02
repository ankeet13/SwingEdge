"""
SwingEdge — Ticker Universes
S&P 500, ASX 200, and custom watchlist.
"""

# ──────────────────────────────────────────────
# S&P 500 — Top 100 by market cap (keeps scans fast)
# Full 500 would work but takes longer to scan
# ──────────────────────────────────────────────
SP500 = [
    # Tech
    "AAPL", "MSFT", "NVDA", "GOOGL", "META", "AVGO", "TSLA", "AMD", "QCOM",
    "CRM", "ORCL", "ADBE", "INTC", "TXN", "CSCO", "IBM", "INTU", "SNPS",
    "CDNS", "KLAC", "LRCX", "MRVL", "PLTR", "COIN", "PYPL", "SQ", "SHOP",
    "NET", "SNOW", "DDOG", "MDB", "ZS", "CRWD", "PANW", "FTNT",
    # Healthcare
    "UNH", "JNJ", "LLY", "ABBV", "MRK", "PFE", "TMO", "ABT", "AMGN",
    "GILD", "VRTX", "ISRG", "REGN", "SYK", "BDX", "ZTS", "CI", "HCA",
    "DXCM", "MRNA", "BIIB",
    # Financials
    "JPM", "V", "MA", "BAC", "GS", "BLK", "SPGI", "CB", "MMC", "PNC",
    "USB", "AXP", "ICE", "CME", "SCHW", "MS", "C", "WFC",
    # Consumer Staples
    "PG", "KO", "PEP", "COST", "WMT", "MCD", "MDLZ", "CL", "MO", "PM",
    "STZ", "KHC", "GIS", "HSY", "K", "SJM",
    # Energy
    "XOM", "CVX", "SLB", "EOG", "COP", "MPC", "VLO", "PSX", "OXY",
    "DVN", "HAL", "FANG",
    # Industrials
    "CAT", "DE", "BA", "HON", "UNP", "RTX", "NOC", "GE", "LMT",
    "GD", "ITW", "EMR", "FDX", "UPS", "WM", "RSG", "FAST",
    # Consumer Discretionary
    "AMZN", "HD", "NKE", "LOW", "TGT", "BKNG", "SBUX", "CMG", "ROST",
    "DHI", "LEN", "GM", "F", "EBAY", "ETSY", "ABNB",
    # Utilities
    "NEE", "DUK", "SO", "AEP", "D", "EXC", "SRE", "XEL", "WEC", "ES",
    # Materials
    "LIN", "APD", "SHW", "ECL", "NEM", "FCX", "NUE", "CF",
    # Real Estate
    "PLD", "AMT", "CCI", "EQIX", "SPG", "O", "DLR", "PSA",
    # Communication
    "GOOGL", "META", "NFLX", "DIS", "CMCSA", "T", "VZ", "TMUS", "CHTR",
    # Other popular
    "BRK-B", "SOFI", "RIVN", "LCID", "NIO", "MARA", "RIOT",
]

# ──────────────────────────────────────────────
# ASX 200 — Top 60 Australian stocks by market cap
# Suffix .AX for Yahoo Finance
# ──────────────────────────────────────────────
ASX200 = [
    "BHP.AX", "CBA.AX", "CSL.AX", "NAB.AX", "WBC.AX", "ANZ.AX", "FMG.AX",
    "WES.AX", "MQG.AX", "WOW.AX", "RIO.AX", "TLS.AX", "ALL.AX", "STO.AX",
    "WDS.AX", "COL.AX", "GMG.AX", "TCL.AX", "REA.AX", "QBE.AX", "SUN.AX",
    "IAG.AX", "ORG.AX", "MIN.AX", "SHL.AX", "AMC.AX", "NCM.AX", "RHC.AX",
    "JHX.AX", "BXB.AX", "CPU.AX", "APA.AX", "MPL.AX", "TWE.AX", "SGP.AX",
    "ORI.AX", "EDV.AX", "SOL.AX", "QAN.AX", "ASX.AX", "XRO.AX", "CAR.AX",
    "SEK.AX", "ALD.AX", "IGO.AX", "LYC.AX", "PLS.AX", "DRR.AX", "S32.AX",
    "NST.AX", "EVN.AX", "ILU.AX", "SFR.AX", "WHC.AX", "NHC.AX", "BOQ.AX",
    "BEN.AX", "HVN.AX", "JBH.AX", "PMV.AX",
]

# ──────────────────────────────────────────────
# CUSTOM WATCHLIST — Add your own tickers here
# Supports any Yahoo Finance ticker format:
#   US stocks:   AAPL, TSLA
#   ASX stocks:  BHP.AX, CBA.AX
#   Crypto:      BTC-USD, ETH-USD
#   Forex:       AUDUSD=X, EURUSD=X
# ──────────────────────────────────────────────
CUSTOM = [
    # Add your tickers here
    # "AAPL",
    # "BTC-USD",
    # "AUDUSD=X",
]

# ──────────────────────────────────────────────
# UNIVERSE BUILDER — combines selected markets
# ──────────────────────────────────────────────
def get_universe(markets=None):
    """
    Returns a deduplicated list of tickers based on selected markets.
    
    Args:
        markets: list of strings from ["sp500", "asx200", "custom"]
                 If None, defaults to all markets.
    
    Returns:
        List of unique ticker strings.
    """
    if markets is None:
        markets = ["sp500", "asx200", "custom"]

    universe = []
    market_map = {
        "sp500": SP500,
        "asx200": ASX200,
        "custom": CUSTOM,
    }

    for market in markets:
        key = market.lower().strip()
        if key in market_map:
            universe.extend(market_map[key])
        else:
            # Assume it's a raw ticker
            universe.append(market)

    # Deduplicate while preserving order
    seen = set()
    unique = []
    for ticker in universe:
        if ticker not in seen:
            seen.add(ticker)
            unique.append(ticker)

    return unique