"""
SwingEdge — Main Entry Point
Run the full pipeline: scan → score → rank → recommend → dashboard.

Usage:
    python main.py                          # Full scan (S&P 500 + ASX 200)
    python main.py --markets sp500          # S&P 500 only
    python main.py --markets asx200         # ASX 200 only
    python main.py --custom AAPL NVDA TSLA  # Custom tickers
    python main.py --quick                  # Quick scan (10 stocks, no ML)
    python main.py --backtest               # Run backtest instead of scan
"""

import argparse
import sys
import os
import time
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config.settings import TOP_N_RESULTS, DEFAULT_ACCOUNT_SIZE
from config.tickers import get_universe
import config.tickers as ticker_config
from scanner.screener import scan_universe, print_top_picks
from dashboard.generator import generate_dashboard
from ml.backtest import backtest_multi


BANNER = """
╔══════════════════════════════════════════════════════════╗
║                                                          ║
║     ███████╗██╗    ██╗██╗███╗   ██╗ ██████╗              ║
║     ██╔════╝██║    ██║██║████╗  ██║██╔════╝              ║
║     ███████╗██║ █╗ ██║██║██╔██╗ ██║██║  ███╗             ║
║     ╚════██║██║███╗██║██║██║╚██╗██║██║   ██║             ║
║     ███████║╚███╔███╔╝██║██║ ╚████║╚██████╔╝             ║
║     ╚══════╝ ╚══╝╚══╝ ╚═╝╚═╝  ╚═══╝ ╚═════╝             ║
║                                                          ║
║     ███████╗██████╗  ██████╗ ███████╗                    ║
║     ██╔════╝██╔══██╗██╔════╝ ██╔════╝                    ║
║     █████╗  ██║  ██║██║  ███╗█████╗                      ║
║     ██╔══╝  ██║  ██║██║   ██║██╔══╝                      ║
║     ███████╗██████╔╝╚██████╔╝███████╗                    ║
║     ╚══════╝╚═════╝  ╚═════╝ ╚══════╝                    ║
║                                                          ║
║     AI-Powered Swing Trade Scanner                       ║
║     v1.0.0                                               ║
║                                                          ║
╚══════════════════════════════════════════════════════════╝
"""

# Default ML training tickers — diverse, liquid stocks
ML_TRAIN_TICKERS = [
    "AAPL", "MSFT", "GOOGL", "AMZN", "NVDA",
    "JPM", "XOM", "JNJ", "PG", "HD",
]


def main():
    args = parse_args()
    print(BANNER)
    print(f"  Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"  Account Size: ${args.account:,.0f}")

    if args.backtest:
        run_backtest(args)
    else:
        run_scan(args)


def run_scan(args):
    """Run the full scan pipeline."""

    # Determine markets
    markets = []
    if args.custom:
        ticker_config.CUSTOM = [t.upper() for t in args.custom]
        markets = ["custom"]
        print(f"  Mode: Custom scan ({len(args.custom)} tickers)")
    elif args.markets:
        markets = [m.lower() for m in args.markets]
        print(f"  Mode: {', '.join(markets)}")
    else:
        markets = ["sp500", "asx200"]
        print(f"  Mode: Full scan (S&P 500 + ASX 200)")

    tickers = get_universe(markets)
    print(f"  Universe: {len(tickers)} stocks")
    print(f"  ML Model: {'Enabled' if not args.no_ml else 'Disabled'}")

    # Determine ML training tickers
    train_tickers = ML_TRAIN_TICKERS if not args.no_ml else None

    # Run scan
    start = time.time()
    result = scan_universe(
        markets=markets,
        top_n=args.top_n,
        use_ml=not args.no_ml,
        train_tickers=train_tickers,
    )
    elapsed = time.time() - start

    # Print results to console
    print_top_picks(result)

    # Generate dashboard
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    dashboard_path = f"output/dashboard_{timestamp}.html"
    generate_dashboard(result, output_path=dashboard_path)

    # Also save as latest
    generate_dashboard(result, output_path="output/dashboard.html")

    # Summary
    stats = result.get("scan_stats", {})
    print(f"\n{'═' * 60}")
    print(f"  ✅ Scan Complete")
    print(f"{'═' * 60}")
    print(f"  Stocks scanned:  {stats.get('successful', 0)}")
    print(f"  Actionable:      {stats.get('actionable_count', 0)}")
    print(f"  Total time:      {elapsed:.1f}s")
    print(f"  Dashboard:       {os.path.abspath(dashboard_path)}")
    print(f"  Latest:          {os.path.abspath('output/dashboard.html')}")
    print(f"\n  Open the dashboard in your browser to see full results.")


def run_backtest(args):
    """Run backtest mode."""
    print(f"\n  Mode: Backtest")

    if args.custom:
        tickers = [t.upper() for t in args.custom]
    else:
        tickers = ML_TRAIN_TICKERS

    print(f"  Tickers: {', '.join(tickers)}")
    print(f"  Period:  {args.bt_period}")
    print(f"  Min Score: {args.bt_min_score}")

    result = backtest_multi(
        tickers=tickers,
        period=args.bt_period,
        min_score=args.bt_min_score,
    )

    print(f"\n{'═' * 60}")
    print(f"  Backtest Results")
    print(f"{'═' * 60}")
    print(f"  Total Trades:  {result.get('total_trades', 0)}")
    print(f"  Win Rate:      {result.get('win_rate', 0)}%")
    print(f"  Total Return:  {result.get('total_return', 0)}%")
    print(f"  Avg Return:    {result.get('avg_return', 0)}%")
    print(f"  Profit Factor: {result.get('profit_factor', 0)}")
    print(f"  Avg Hold:      {result.get('avg_hold_days', 0)} days")
    print(f"  Best Trade:    +{result.get('best_trade', 0)}%")
    print(f"  Worst Trade:   {result.get('worst_trade', 0)}%")

    if result.get("stocks"):
        print(f"\n  Per-Stock Breakdown:")
        for ticker, data in result["stocks"].items():
            print(f"    {ticker:10s} | "
                  f"Trades: {data['total_trades']:3d} | "
                  f"Win: {data['win_rate']:5.1f}% | "
                  f"Return: {data['total_return']:+7.2f}% | "
                  f"PF: {data['profit_factor']:.2f}")


def parse_args():
    parser = argparse.ArgumentParser(
        description="SwingEdge — AI-Powered Swing Trade Scanner",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py                            Full scan (S&P 500 + ASX 200)
  python main.py --markets sp500            S&P 500 only
  python main.py --markets sp500 asx200     Both markets
  python main.py --custom AAPL NVDA TSLA    Custom tickers
  python main.py --custom AAPL --no-ml      Skip ML (faster)
  python main.py --quick                    Quick scan (10 popular stocks)
  python main.py --top-n 10                 Show top 10 results
  python main.py --account 50000            Set account size to $50k
  python main.py --backtest                 Run backtest
  python main.py --backtest --custom AAPL MSFT --bt-period 2y
        """
    )

    parser.add_argument("--markets", nargs="+",
                        help="Markets to scan: sp500, asx200, custom")
    parser.add_argument("--custom", nargs="+",
                        help="Custom ticker list (e.g., AAPL NVDA TSLA)")
    parser.add_argument("--top-n", type=int, default=TOP_N_RESULTS,
                        help=f"Number of top results (default: {TOP_N_RESULTS})")
    parser.add_argument("--no-ml", action="store_true",
                        help="Disable ML scoring (faster scan)")
    parser.add_argument("--account", type=float, default=DEFAULT_ACCOUNT_SIZE,
                        help=f"Account size for position sizing (default: ${DEFAULT_ACCOUNT_SIZE:,})")
    parser.add_argument("--quick", action="store_true",
                        help="Quick scan — 10 popular stocks, no ML")

    # Backtest options
    parser.add_argument("--backtest", action="store_true",
                        help="Run backtest instead of live scan")
    parser.add_argument("--bt-period", default="2y",
                        help="Backtest period (default: 2y)")
    parser.add_argument("--bt-min-score", type=float, default=15.0,
                        help="Minimum score to trigger backtest trade (default: 15)")

    args = parser.parse_args()

    # Quick mode overrides
    if args.quick:
        args.custom = ["AAPL", "NVDA", "MSFT", "GOOGL", "AMZN",
                        "TSLA", "BHP.AX", "CBA.AX", "JPM", "XOM"]
        args.no_ml = True

    # Update account size globally
    if args.account != DEFAULT_ACCOUNT_SIZE:
        import config.settings as settings
        settings.DEFAULT_ACCOUNT_SIZE = args.account

    return args


if __name__ == "__main__":
    main()