import os
import time
from datetime import datetime, timezone

import requests
from dotenv import load_dotenv

load_dotenv()
FINNHUB_API_KEY = os.getenv("FINNHUB_API_KEY")
DATES = ["2026-04-23", "2026-06-01", "2026-09-15"]


def finnhub_news(symbol, date):
    """ 
    Fetch news for a given symbol and date.
    Input: symbol: stock ID/ crypto currency ID, date: YYYY-MM-DD
    Output: Return a list dict: headline, summary, source, datetime (unix, UTC), url
    """

    params = {"symbol": symbol, "from": date, "to": date, "token": FINNHUB_API_KEY}
    r = requests.get("https://finnhub.io/api/v1/company-news", params=params, timeout=30)
    r.raise_for_status()
    return r.json()

def gdelt_news(query, date):
    """ 
    Find news using GDELT by query and date
    Input: query: search query, date: YYYY-MM-DD
    Output: a list of dict, each dict contains: title, url, domain, seendate
    """

    d = date.replace("-", "")
    params = {
        "query": query,
        "mode": "artlist",
        "format": "json",
        "maxrecords": 50,
        "startdatetime": d + "000000",
        "enddatetime": d + "235959",
    }
    r = requests.get("https://api.gdeltproject.org/api/v2/doc/doc", params=params, timeout=30)
    r.raise_for_status()

    if not r.text.strip().startswith("{"):
        return []
    return r.json().get("articles", [])

if __name__ == "__main__":
    if not FINNHUB_API_KEY:
        print(" No FINNHUB_API_KEY in .env")
        raise SystemExit
    
    for date in DATES:
        print(f"\n==== {date} ====")

        for sym in ["TSLA", "BMRN"]:
            try:
                items = finnhub_news(sym,date)
                print (f"Finnhub {sym}: {len(items)} news")
                for item in items[:2]:
                    t = datetime.fromtimestamp(item["datetime"], tz=timezone.utc).strftime("%Y-%m-%d %H:%M")
                    print (f" [{t}] {item['source']}: {item['headline'][:90]}")

            except Exception as e:
                print(f"Finnhub {sym} error: {e}")
            time.sleep(1.1)


        # for q in ["bitcoin sourcelang:english", "ethereum sourcelang:english"]:
        #     try:
        #         articles = gdelt_news(q, date)
        #         print (f"GDELT {q}: {len(articles)} news")
        #         for art in articles[:2]:
        #             print (f" [{art['seendate']}] {art['domain']}: {art['title'][:90]}")

        #     except Exception as e:
        #         print(f"GDELT {q} error: {e}")
        #     time.sleep(5)