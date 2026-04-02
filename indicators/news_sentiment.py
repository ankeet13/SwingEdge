"""
SwingEdge — News Sentiment Analysis
Uses Yahoo Finance news data to gauge sentiment around a stock.
"""

import yfinance as yf
import json
import urllib.request
import re
from datetime import datetime, timedelta
import sys, os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from data.cache import DataCache

news_cache = DataCache(default_ttl=1800)  # 30 min cache

BULLISH_WORDS = [
    "upgrade", "beat", "surge", "rally", "breakout", "bullish", "growth",
    "outperform", "buy", "strong", "record", "high", "gain", "rise",
    "positive", "boost", "exceed", "profit", "revenue beat", "upside",
    "momentum", "recovery", "innovation", "expansion", "dividend",
    "overweight", "reiterate buy", "price target raised", "top pick",
    "analyst upgrade", "raises guidance", "accelerat", "soar",
]

BEARISH_WORDS = [
    "downgrade", "miss", "crash", "plunge", "bearish", "decline", "sell",
    "underperform", "weak", "loss", "drop", "negative", "cut", "warning",
    "layoff", "restructur", "debt", "risk", "concern", "lawsuit",
    "investigation", "recall", "underweight", "price target cut",
    "guidance lower", "disappointing", "headwind", "slump", "tumble",
    "analyst downgrade", "lowers guidance", "fear", "trouble",
]

NEUTRAL_WORDS = [
    "hold", "maintain", "unchanged", "mixed", "inline", "steady",
    "flat", "sideways", "neutral", "market perform",
]


def analyze_news_sentiment(ticker: str) -> dict:
    """
    Analyze news headlines for sentiment signal.
    Tries multiple methods to fetch news from Yahoo Finance.
    """
    cache_key = f"news_{ticker}"
    cached = news_cache.get(cache_key)
    if cached is not None:
        return cached

    try:
        news = []

        # Method 1: yfinance .news attribute
        try:
            stock = yf.Ticker(ticker)
            raw_news = stock.news
            if raw_news and len(raw_news) > 0:
                news = raw_news
        except:
            pass

        # Method 2: yfinance get_news()
        if not news:
            try:
                stock = yf.Ticker(ticker)
                raw_news = stock.get_news()
                if raw_news and len(raw_news) > 0:
                    news = raw_news
            except:
                pass

        # Method 3: Yahoo Finance search API
        if not news:
            try:
                url = f"https://query2.finance.yahoo.com/v1/finance/search?q={ticker}&newsCount=10&quotesCount=0"
                headers = {
                    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
                }
                req = urllib.request.Request(url, headers=headers)
                resp = urllib.request.urlopen(req, timeout=5)
                data_raw = json.loads(resp.read().decode())
                news = data_raw.get("news", [])
            except:
                pass

        # Method 4: Yahoo Finance quote page news
        if not news:
            try:
                url = f"https://query1.finance.yahoo.com/v8/finance/chart/{ticker}?range=5d&interval=1d&includePrePost=false&events=div,splits"
                headers = {
                    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
                }
                req = urllib.request.Request(url, headers=headers)
                resp = urllib.request.urlopen(req, timeout=5)
                # This won't have news but confirms ticker is valid
            except:
                pass

        if not news or len(news) == 0:
            result = _no_news()
            news_cache.set(cache_key, result)
            return result

        bullish_count = 0
        bearish_count = 0
        neutral_count = 0
        headlines = []
        recent_count = 0
        now = datetime.now()

        for item in news[:20]:
            title = ""
            pub_date = None

            if isinstance(item, dict):
                # Handle multiple possible field names
                title = (item.get("title", "") or
                         item.get("headline", "") or
                         item.get("text", "") or "")

                # Try multiple date fields
                pub_ts = (item.get("providerPublishTime", 0) or
                          item.get("publish_time", 0) or
                          item.get("published", 0) or
                          item.get("publishedAt", 0))

                if isinstance(pub_ts, (int, float)) and pub_ts > 0:
                    try:
                        pub_date = datetime.fromtimestamp(pub_ts)
                    except:
                        pass
                elif isinstance(pub_ts, str):
                    try:
                        pub_date = datetime.fromisoformat(pub_ts.replace("Z", "+00:00").replace("+00:00", ""))
                    except:
                        pass

                # Also check nested content
                if not title and "content" in item:
                    content = item["content"]
                    if isinstance(content, dict):
                        title = content.get("title", "") or content.get("headline", "")
                    elif isinstance(content, str):
                        title = content[:100]

            elif hasattr(item, "title"):
                title = str(item.title) if item.title else ""
            elif isinstance(item, str):
                title = item

            if not title:
                continue

            title_lower = title.lower()

            # Check for recent news (last 3 days)
            if pub_date and (now - pub_date).days <= 3:
                recent_count += 1

            # Score headline
            bull_hits = sum(1 for w in BULLISH_WORDS if w in title_lower)
            bear_hits = sum(1 for w in BEARISH_WORDS if w in title_lower)

            if bull_hits > bear_hits:
                bullish_count += 1
                sentiment = "bullish"
            elif bear_hits > bull_hits:
                bearish_count += 1
                sentiment = "bearish"
            else:
                neutral_count += 1
                sentiment = "neutral"

            headlines.append({
                "title": title[:120],
                "sentiment": sentiment,
                "date": pub_date.strftime("%Y-%m-%d") if pub_date else "",
            })

        total = bullish_count + bearish_count + neutral_count
        if total == 0:
            result = _no_news()
            news_cache.set(cache_key, result)
            return result

        # Calculate sentiment score (-1 to +1)
        score = (bullish_count - bearish_count) / total

        if score > 0.3:
            sentiment = "BULLISH"
            detail = f"News sentiment is bullish — {bullish_count} positive vs {bearish_count} negative headlines."
        elif score > 0.1:
            sentiment = "LEAN_BULLISH"
            detail = f"News sentiment leans slightly bullish ({bullish_count} positive, {bearish_count} negative)."
        elif score < -0.3:
            sentiment = "BEARISH"
            detail = f"News sentiment is bearish — {bearish_count} negative vs {bullish_count} positive headlines."
        elif score < -0.1:
            sentiment = "LEAN_BEARISH"
            detail = f"News sentiment leans bearish ({bearish_count} negative, {bullish_count} positive)."
        else:
            sentiment = "NEUTRAL"
            detail = f"News sentiment is mixed ({bullish_count} positive, {bearish_count} negative, {neutral_count} neutral)."

        if recent_count >= 3:
            detail += f" High news activity ({recent_count} articles in last 3 days) — potential catalyst."

        result = {
            "signal": round(score, 2),
            "sentiment": sentiment,
            "bullish_count": bullish_count,
            "bearish_count": bearish_count,
            "neutral_count": neutral_count,
            "total_headlines": total,
            "recent_count": recent_count,
            "headlines": headlines[:5],
            "detail": detail,
        }
        news_cache.set(cache_key, result)
        return result

    except Exception as e:
        result = _no_news(str(e))
        news_cache.set(cache_key, result)
        return result


def _no_news(err=""):
    return {
        "signal": 0,
        "sentiment": "N/A",
        "bullish_count": 0,
        "bearish_count": 0,
        "neutral_count": 0,
        "total_headlines": 0,
        "recent_count": 0,
        "headlines": [],
        "detail": f"No news data available.{' ' + err if err else ''}",
    }


if __name__ == "__main__":
    print("=" * 60)
    print("  SwingEdge — News Sentiment Test")
    print("=" * 60)

    for ticker in ["AAPL", "JNJ", "NVDA", "TSLA", "XOM"]:
        result = analyze_news_sentiment(ticker)
        emoji = "🟢" if result["signal"] > 0.1 else "🔴" if result["signal"] < -0.1 else "⚪"
        print(f"\n  {emoji} {ticker}: {result['sentiment']} (score: {result['signal']:+.2f})")
        print(f"    Headlines: {result['total_headlines']} total, {result['recent_count']} recent")
        print(f"    {result['detail']}")
        for h in result["headlines"][:3]:
            se = "+" if h["sentiment"] == "bullish" else "-" if h["sentiment"] == "bearish" else "="
            print(f"    [{se}] {h['title'][:80]}")