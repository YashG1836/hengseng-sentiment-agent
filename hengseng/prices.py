"""Hourly bars from Yahoo Finance, and support/resistance levels."""
import numpy as np
import pandas as pd
import yfinance as yf

from . import config


def load_bars(exchange, refresh=False, days=180):
    """Long table: ticker, start (UTC bar start), local, date, open, high, low, close."""
    cache = config.CACHE / f"bars_{exchange.key}.csv"
    if cache.exists() and not refresh:
        bars = pd.read_csv(cache, parse_dates=["start"])
    else:
        frames = []
        for t in [a.ticker for a in exchange.assets] + [exchange.index]:
            df = yf.Ticker(t).history(period=f"{days}d", interval="60m", auto_adjust=False)
            if df.empty:
                raise RuntimeError(f"Yahoo returned no bars for {t}")
            df = df.rename(columns=str.lower)[["open", "high", "low", "close"]].dropna()
            df.insert(0, "start", df.index.tz_convert("UTC"))
            df.insert(0, "ticker", t)
            frames.append(df.reset_index(drop=True))
        bars = pd.concat(frames)
        config.CACHE.mkdir(parents=True, exist_ok=True)
        bars.to_csv(cache, index=False)
    bars["start"] = pd.to_datetime(bars["start"], utc=True)
    # A bar that is still trading has no final close yet.
    bars = bars[bars["start"] + pd.Timedelta(hours=1) <= pd.Timestamp.now("UTC")]
    bars["local"] = bars["start"].dt.tz_convert(exchange.tz)
    bars["date"] = bars["local"].dt.date
    return bars.sort_values(["ticker", "start"]).reset_index(drop=True)


def levels(bars, lookback=130, width=0.012):
    """Nearest support and resistance from hourly swing points.

    A swing high (low) is the highest (lowest) bar within 3 bars on each side. Swings closer than
    `width` are merged into one level. More touches make a stronger level.
    """
    b = bars.tail(lookback).reset_index(drop=True)
    price, points = b["close"].iloc[-1], []
    for i in range(3, len(b) - 3):
        around = b.iloc[i - 3:i + 4]
        if b["high"][i] == around["high"].max():
            points.append(b["high"][i])
        if b["low"][i] == around["low"].min():
            points.append(b["low"][i])
    groups = []
    for p in sorted(points):
        if groups and p / np.mean(groups[-1]) - 1 < width:
            groups[-1].append(p)
        else:
            groups.append([p])
    found = [(float(np.mean(g)), len(g)) for g in groups]
    below = [x for x in found if x[0] < price * 0.998]
    above = [x for x in found if x[0] > price * 1.002]
    # At a new high or low there is no swing on that side, so use the extreme of the window.
    support = max(below, default=(float(b["low"].min()), 0), key=lambda x: x[0])
    resistance = min(above, default=(float(b["high"].max()), 0), key=lambda x: x[0])
    return {"support": support[0], "support_touches": support[1],
            "resistance": resistance[0], "resistance_touches": resistance[1]}
