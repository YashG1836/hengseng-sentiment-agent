"""Recent news per asset from Exa, or from Tavily when only that key is set."""
import json
from datetime import datetime, timedelta, timezone

import pandas as pd
import requests

from . import config

COLUMNS = ["ticker", "title", "url", "published_at", "text", "provider"]


def query(asset, exchange):
    word = asset.aliases[0]
    return f"{word} {asset.name} 股價 最新消息" if exchange.lang == "zh" else f"{word} 주가 전망 뉴스"


def search_exa(asset, exchange, days):
    since = (datetime.now(timezone.utc) - timedelta(days=days)).strftime("%Y-%m-%dT00:00:00.000Z")
    r = requests.post("https://api.exa.ai/search", timeout=60, headers={"x-api-key": config.EXA_API_KEY}, json={
        "query": query(asset, exchange), "type": "auto", "category": "news", "numResults": 10,
        "startPublishedDate": since, "contents": {"highlights": True}})
    r.raise_for_status()
    return [dict(ticker=asset.ticker, title=x.get("title") or "", url=x["url"], published_at=x.get("publishedDate"),
                 text=" ".join(x.get("highlights") or [])[:600], provider="exa") for x in r.json()["results"]]


def search_tavily(asset, exchange, days):
    since = (datetime.now(timezone.utc) - timedelta(days=days)).strftime("%Y-%m-%d")
    r = requests.post("https://api.tavily.com/search", timeout=60,
                      headers={"Authorization": f"Bearer {config.TAVILY_API_KEY}"},
                      json={"query": query(asset, exchange), "topic": "news", "max_results": 10,
                            "start_date": since, "filter_by_published_date": True})
    r.raise_for_status()
    return [dict(ticker=asset.ticker, title=x.get("title") or "", url=x["url"], published_at=x.get("published_date"),
                 text=(x.get("content") or "")[:600], provider="tavily") for x in r.json()["results"]]


def collect(exchange, days=config.SOCIAL_DAYS, refresh=False):
    cache = config.CACHE / f"news_{exchange.key}.json"
    search = search_exa if config.EXA_API_KEY else search_tavily if config.TAVILY_API_KEY else None
    if cache.exists() and not refresh:
        rows = json.loads(cache.read_text())
    elif search is None:
        print("  news: no EXA_API_KEY or TAVILY_API_KEY, so this run has no news")
        rows = []
    else:
        rows = [x for a in exchange.assets for x in search(a, exchange, days)]
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps(rows, ensure_ascii=False))
    df = pd.DataFrame(rows, columns=COLUMNS)
    df["published_at"] = pd.to_datetime(df["published_at"], utc=True, errors="coerce", format="mixed")
    since = pd.Timestamp.now("UTC") - pd.Timedelta(days=days + 1)
    # Many pages give a date without a time. The model may use those only once that day is over.
    date_only = df["published_at"] == df["published_at"].dt.normalize()
    df["known_at"] = df["published_at"] + pd.to_timedelta(date_only.astype(int), unit="D")
    # Undated pages cannot be placed on the time axis, so they are left out.
    return df[df["published_at"] >= since].drop_duplicates(["ticker", "url"]).reset_index(drop=True)
