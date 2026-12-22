import json
import os
import time

import pandas as pd
import requests
from dotenv import load_dotenv

load_dotenv()
FINNHUB_KEY = os.getenv("FINNHUB_API_KEY")

SYMBOLS = ["TSLA", "BMRN"]

NEWS_START = "2026-04-20"
NEWS_END = "2026-11-30"

KEEP_FIELDS = ["id", "datetime", "headline", "summary", "source", "url"]
CAP_WARNING = 240

def finnhub_news_one_day(symbol, date, max_retries=3):
    """
    Fetch news of one SYMBOL on 1 day from Finnhub
    Input: symbol: stock ID/ crypto currency ID, date: YYYY-MM-DD, max_retries: number of retries if request fails
    Output: List of news articles (dict) with fields: id, datetime, headline, summary, source, url
    """
    
    params = {
        "symbol": symbol,
        "from": date,
        "to": date,
        "token": FINNHUB_KEY
    }
    for attempt in range (1, max_retries + 1):
        r = requests.get("https://finnhub.io/api/v1/company-news", params=params, timeout=30)
        if r.status_code == 429:
            print(f" 429 Too Many Requests. Waiting for 60 seconds before retrying... (Attempt {attempt}/{max_retries})")
            time.sleep(60)
            continue
        r.raise_for_status()
        return r.json()
    raise RuntimeError(f"Failed to fetch news for {symbol} on {date} after {max_retries} attempts due to rate limiting.")

def clean_article(article):
    """
    From a Finnhub article, create a new dict with only fields in KEEP_FIELDS
    Input: article: dict
    Output: dict with fields in KEEP_FIELDS
    """
    
    return {k: article[k] for k in KEEP_FIELDS if k in article}

def news_path(symbol, date):
    """
    Path for cache file of news for a given symbol and date
    """
    
    return os.path.join("data","raw", "news", symbol, f"{date}.json")

def fetch_symbol(symbol):
    """
    Download news for a given symbol from NEWS_START to NEWS_END
    Input: symbol: stock ID/ crypto currency ID
    Output: Dict stats for summary
    """
    
    os.makedirs(os.path.join("data", "raw", "news", symbol), exist_ok=True)
    stats = {"fetched": 0,
             "cached": 0, 
             "errors": 0,
             "near_cap": []}
    
    for day in pd.date_range(NEWS_START, NEWS_END, freq="D"):
        date = day.strftime("%Y-%m-%d")
        path = news_path(symbol, date)
        
        if os.path.exists(path):
            stats["cached"] +=1
            continue
        try: 
            raw = finnhub_news_one_day(symbol, date)
        except Exception as e:
            print(f" {symbol} {date}: Error fetching news: {e}")
            stats["errors"] += 1
            time.sleep(1.1)
            continue
        
        articles = [clean_article(a) for a in raw]
        if len(articles) >= CAP_WARNING:
            stats["near_cap"].append(date)
            print (f" WARNING: {symbol} {date}: {len(articles)} news, might be capped ")
            
        with open(path, "w", encoding="utf-8") as f:
            json.dump(articles, f, ensure_ascii=False, indent=1)
            
        print(f" {symbol} {date}: {len(articles)} articles")
        stats["fetched"] += 1
        time.sleep(1.1)  # Sleep to avoid hitting rate limits
        
    return stats

if __name__ == "__main__":
    if not FINNHUB_KEY:
        raise SystemExit("Please set the FINNHUB_API_KEY environment variable in .env file")
    
    for sym in SYMBOLS:
        print(f"\n==== {sym} ====")
        stats = fetch_symbol(sym)
        print(f"Fetched: {stats['fetched']}, Cached: {stats['cached']}, Errors: {stats['errors']}")
        
    if stats["near_cap"]:
        print(f" Some days might be capped ({len(stats['near_cap'])} days): {stats['near_cap'][:10]}")
    if stats["errors"]:
        print(f" Some days had errors ({stats['errors']} days), check logs for details")