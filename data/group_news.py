import glob
import json
import os

import numpy as np
import pandas as pd
import yaml

def load_config(path="config.yaml"):
    """
    Load configuration from a YAML file
    Input: path: path to the YAML file
    Output: dict with configuration
    """
    
    with open(path, "r") as f:
        config = yaml.safe_load(f)
    return config

def trading_days(symbol, start, end):
    """
    Load trading days in range [start, end] for a given symbol
    Input: symbol: stock ID/ crypto currency ID, start: start date, end: end date
    Output: list of trading days
    """
    
    prices = pd.read_csv(f"data/processed/prices/{symbol}.csv", parse_dates=["date"])
    
    days = prices.loc[prices["is_trading_day"], "date"].sort_values().reset_index(drop=True)
    before = days[days < pd.Timestamp(start)]
    if before.empty:
        raise ValueError(f"No trading days found for {symbol} before {start}")
    in_range = days[(days >= pd.Timestamp(start)) & (days <= pd.Timestamp(end))]
    
    return pd.concat([before.iloc[-1:], in_range]).reset_index(drop=True)
    
def load_raw_news(symbol):
    """
    Read all raw news of a symbol and merge into a list
    Input: symbol: stock ID/ crypto currency ID
    Output: list of raw news
    """
    
    articles ={}
    for path in sorted(glob.glob(f"data/raw/news/{symbol}/*.json")):
        with open(path, "r", encoding="utf-8") as f:
            for a in json.load(f):
                articles[a["id"]] = a
    return list(articles.values())

def is_relevant(article, keywords):
    """
    Return True if headline or summary contains at least one keyword
    Input: article: dict with keys "headline" and "summary", keywords: list of keywords
    Output: True if relevant, False otherwise
    """
    
    text = (str(article.get("headline","")) + " " + str(article.get("summary",""))).lower()
    return any(k.lower() in text for k in keywords)

def assign_to_days(articles, days, tz, close_time):
    """
    Assign each article to a trading day (16:00)
    Input:  articles: list of dicts with keys "datetime",
            days: list of trading days, 
            tz: timezone,
            close_time: time string
    Output: dict {date: [list of articles] }
    """
    
    closes = np.array([pd.Timestamp(f"{d.date()} {close_time}", tz=tz).tz_convert("UTC").value for d in days])
    by_day = {d.strftime("%Y-%m-%d"): [] for d in days.iloc[1:]}
    for a in articles:
        ts = pd.Timestamp(a["datetime"], unit="s", tz="UTC").value
        i = np.searchsorted(closes, ts, side="right")
        if i == 0 or i >= len(closes):
            continue
        by_day[days.iloc[i].strftime("%Y-%m-%d")].append(a)
    return by_day

def to_prompt_article(a, tz, max_chars):
    """
    Summarize an article for prompt
    Input: a: dict with keys "headline", "summary", "source", "datetime", tz: timezone, max_chars: maximum number of characters
    Output: dict with keys "time", headline", "summary", "source"
    """
    
    t = pd.Timestamp(a["datetime"], unit="s", tz="UTC").tz_convert(tz)
    return {
        "time": t.strftime("%Y-%m-%d %H:%M"),
        "headline": a.get("headline",""),
        "summary": a.get("summary","")[:max_chars],
        "source": a.get("source", "")
    }

if __name__ == "__main__":
    cfg = load_config()
    tz, close_time = cfg["market"]["timezone"], cfg["market"]["close_time"]
    max_n = cfg["news"]["max_articles_per_day"]
    max_chars = cfg["news"]["max_chars_per_article"]
    os.makedirs("data/processed/news_by_day", exist_ok=True)
    
    for sym in cfg["symbols"]:
        days = trading_days(sym, cfg["dates"]["warmup_start"], cfg["dates"]["eval_end"])
        articles = load_raw_news(sym)
        by_day = assign_to_days(articles, days, tz, close_time)

        out, n_capped = {}, 0
        for date, arts in by_day.items():
            rel = [a for a in arts if is_relevant(a, cfg["keywords"][sym])]
            # sorted(..., key=..., reverse=True): sắp theo thời điểm đăng, mới nhất trước
            rel = sorted(rel, key=lambda a: a["datetime"], reverse=True)
            if len(rel) > max_n:
                n_capped += 1
            out[date] = {
                "n_all": len(arts),
                "n_relevant": len(rel),
                "articles": [to_prompt_article(a, tz, max_chars) for a in rel[:max_n]],
            }

        with open(f"data/processed/news_by_day/{sym}.json", "w", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False, indent=1)    
            
            
        n_days = len(out)
        has_news = sum(1 for d in out.values() if d["n_relevant"] > 0)
        assigned = sum(d["n_all"] for d in out.values())
        print(f"\n===== {sym} =====")
        print(f"Downloaded {len(articles)} articles | Assigned {assigned}")
        print(f"Trading {n_days} ({min(out)} → {max(out)}) ")
        print(f"Days with >= 1 relevant news: {has_news}/{n_days} ({has_news / n_days:.0%})")
        print(f"Days with > {max_n} relevant news: {n_capped}/{n_days} ({n_capped / n_days:.0%})")
        print(f"Saved to data/processed/news_by_day/{sym}.json")