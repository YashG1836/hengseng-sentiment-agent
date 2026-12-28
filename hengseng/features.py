"""Build the model table: one row per (ticker, hourly bar) with only what was known before that bar.

Timing. For a target bar that starts at time T:
- the last known price is the close of the bar before it, so an overnight gap is part of the target;
- posts and news count only if they were published at least DELAY before T;
- likes and views are NOT used here. They are read when the page is scraped, so they contain
  reactions that came after T. They are used in the report, where nothing is being predicted.
"""
import numpy as np
import pandas as pd

DELAY = pd.Timedelta(minutes=5)
PRICE = ["r1", "r3", "r7", "gap_ma20", "index_r1", "index_r7", "open_bar"]
SENTIMENT = ["sent_6h", "sent_24h", "sent_change", "buzz"]


def price_features(bars, exchange):
    idx = bars[bars["ticker"] == exchange.index].set_index("start")["close"]
    out = []
    for asset in exchange.assets:
        b = bars[bars["ticker"] == asset.ticker].reset_index(drop=True)
        logp = np.log(b["close"])
        ret = logp.diff()
        ix = np.log(idx.reindex(b["start"], method="ffill").reset_index(drop=True))
        f = pd.DataFrame({
            "ticker": asset.ticker, "start": b["start"], "date": b["date"], "close": b["close"],
            "last_price": b["close"].shift(1), "y": ret, "vol": ret.rolling(40).std().shift(1),
            "r1": ret.shift(1), "r3": (logp - logp.shift(3)).shift(1), "r7": (logp - logp.shift(7)).shift(1),
            "gap_ma20": (logp - logp.rolling(20).mean()).shift(1),
            "index_r1": ix.diff().shift(1), "index_r7": (ix - ix.shift(7)).shift(1),
            "open_bar": (b["date"] != b["date"].shift(1)).astype(float),
        })
        out.append(f)
    df = pd.concat(out).dropna().reset_index(drop=True)
    for c in ["r1", "r3", "r7", "gap_ma20", "index_r1", "index_r7"]:
        df[c] = (df[c] / df["vol"]).clip(-5, 5)     # comparable between calm and volatile stocks
    return df


def sentiment_at(posts, times):
    """Sentiment features of one ticker at each time. `posts` needs posted_at and score."""
    posts = posts.sort_values("posted_at")
    t = posts["posted_at"].astype("int64").to_numpy()
    unit = pd.Timedelta(1, posts["posted_at"].dt.unit).value       # ns per stored tick
    known = (pd.DatetimeIndex(times) - DELAY).as_unit(posts["posted_at"].dt.unit).asi8
    cum = np.concatenate([[0.0], np.cumsum(posts["score"].to_numpy())])

    def window(hours):
        end = np.searchsorted(t, known, side="right")
        start = np.searchsorted(t, known - int(pd.Timedelta(hours=hours).value / unit), side="right")
        n = end - start
        return (cum[end] - cum[start]) / (n + 3), n      # +3 pulls thin windows towards neutral

    s6, _ = window(6)
    s24, n24 = window(24)
    s120, n120 = window(120)
    return pd.DataFrame({"sent_6h": s6, "sent_24h": s24, "sent_change": s24 - s120,
                         "buzz": np.log1p(n24) - np.log1p(n120 / 5)})


def build(bars, posts, exchange):
    df = price_features(bars, exchange)
    parts = []
    for ticker, g in df.groupby("ticker", sort=False):
        s = sentiment_at(posts[posts["ticker"] == ticker], g["start"])
        s.index = g.index
        parts.append(s)
    df = df.join(pd.concat(parts))
    # Sentiment needs five days of posts behind it before it means anything.
    first = posts["posted_at"].min() + pd.Timedelta(days=5)
    df["has_sentiment"] = df["start"] >= first
    return df.sort_values(["start", "ticker"]).reset_index(drop=True)


def next_row(bars, posts, exchange):
    """Feature rows for the bar that has not happened yet (n+1)."""
    fake = []
    now = pd.Timestamp.now("UTC").floor("s")
    for t in [a.ticker for a in exchange.assets] + [exchange.index]:
        last = bars[bars["ticker"] == t].iloc[-1]
        start = max(now, last["start"] + pd.Timedelta(hours=1))
        new_day = start.tz_convert(exchange.tz).date() != last["date"] or start - last["start"] > pd.Timedelta(hours=3)
        date = last["date"] + pd.Timedelta(days=1) if new_day else last["date"]
        fake.append({**last.to_dict(), "start": start, "date": date})
    df = build(pd.concat([bars, pd.DataFrame(fake)], ignore_index=True), posts, exchange)
    return df.groupby("ticker", sort=False).tail(1).drop(columns=["y", "close"])
