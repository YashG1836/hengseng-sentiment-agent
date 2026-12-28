"""Join everything for one exchange: posts, news, bars, model, and one summary row per ticker."""
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import stats

from . import config, features, model, news, prices, sentiment, social

COST = {"HK": 0.0030, "KR": 0.0025}   # rough round-trip cost: stamp duty or sales tax, fees and spread
P_LIMIT = 0.05


@dataclass
class Result:
    exchange: object
    summary: pd.DataFrame
    scorecard: pd.DataFrame
    oos: pd.DataFrame
    posts: pd.DataFrame
    news: pd.DataFrame
    bars: pd.DataFrame
    placebo_p: float
    validated: bool
    meta: dict = field(default_factory=dict)


def engagement_weight(posts):
    """How much attention a post got compared with other posts of the same source (0.3 to 5).

    Logarithms, because a few posts get most of the views. A number the source does not give is left out.
    """
    w = pd.Series(1.0, index=posts.index)
    num = posts[["views", "likes", "replies"]].apply(pd.to_numeric, errors="coerce")
    num["reactions"] = num[["likes", "replies"]].sum(axis=1, min_count=1)
    for _, g in num.groupby(posts["source"]):
        logs = np.log1p(g[["views", "reactions"]])
        w[g.index] = (logs / logs.mean().where(logs.mean() > 0)).mean(axis=1).fillna(1).clip(0.3, 5)
    return w


def current_sentiment(posts, news_rows):
    """Weighted mean per source, then the plain mean of the sources, so a busy source cannot drown the others."""
    parts = {s: float(np.average(g["score"], weights=g["weight"])) for s, g in posts.groupby("source")}
    if len(news_rows):
        parts["News"] = float(news_rows["score"].mean())
    return (float(np.mean(list(parts.values()))) if parts else 0.0), parts


def usual_telegram(earlier):
    """Telegram is the only source with history before the window. Its earlier average shows what is normal there."""
    g = earlier[earlier["source"] == "Telegram"]
    return round(float(g["score"].mean()), 2) if len(g) >= 20 else None


def direction(score):
    return "Bullish" if score > 0.10 else "Bearish" if score < -0.10 else "Neutral"


def run(exchange, source="apify", refresh=False, placebo_rounds=60):
    print(f"[{exchange.name}]")
    posts = social.collect(exchange, source, refresh)
    words = {a.ticker: list(a.aliases) for a in exchange.assets}
    posts["score"] = sentiment.score(posts["text"].tolist(), exchange.lang, [words[t] for t in posts["ticker"]])
    items = news.collect(exchange, refresh=refresh)
    items["score"] = sentiment.score((items["title"] + ". " + items["text"]).tolist(), exchange.lang) if len(items) else []
    bars = prices.load_bars(exchange, refresh)
    now = pd.Timestamp.now("UTC")
    recent = posts[posts["posted_at"] >= now - pd.Timedelta(days=config.SOCIAL_DAYS)].copy()
    recent["weight"] = engagement_weight(recent)
    earlier = posts[posts["posted_at"] < now - pd.Timedelta(days=config.SOCIAL_DAYS)]
    print(f"  posts: {len(posts)} in {config.HISTORY_DAYS} days, {len(recent)} in the last {config.SOCIAL_DAYS} "
          f"({recent['source'].value_counts().to_dict()}), news: {len(items)}")

    # News counts as another dated text for the model.
    usable = features.covers_window(posts, now)
    short_boards = sorted(posts.loc[~usable, "channel"].str.removeprefix("board ").unique())
    cols = ["ticker", "source", "posted_at", "score"]
    signal = pd.concat([posts.loc[usable, cols], items.rename(columns={"known_at": "posted_at"}).assign(source="News")[cols]])
    signal["posted_at"] = pd.to_datetime(signal["posted_at"], utc=True)
    table = features.build(bars, signal, exchange)
    oos = model.walk_forward(table)
    card = model.scorecard(oos)
    placebo_p = model.placebo(table, oos, placebo_rounds) if placebo_rounds else float("nan")
    full = card.set_index("model").loc["with_sentiment"]
    validated = bool(full["p_vs_naive"] < P_LIMIT and full["p_vs_price_only"] < P_LIMIT and placebo_p < P_LIMIT)

    # n+1: refit on everything known, then predict the bar that has not happened yet.
    ahead = features.next_row(bars, signal, exchange)
    predict = model.fit(table)
    ahead["price_only"], ahead["pred"] = predict(ahead)
    miss = (oos["y"] - oos["with_sentiment"]) / oos["vol"]
    split = {flag: miss[oos["open_bar"] == flag] for flag in (0.0, 1.0)}   # opening bars carry the overnight gap

    rows = []
    for a in exchange.assets:
        p, r = recent[recent["ticker"] == a.ticker], items[items["ticker"] == a.ticker]
        f = ahead[ahead["ticker"] == a.ticker].iloc[0]
        score, parts = current_sentiment(p, r)
        score = round(score, 2)
        errors = split[float(f["open_bar"])]
        lo, hi = np.quantile(errors, [0.10, 0.90])
        last = float(f["last_price"])
        cost = COST[exchange.key]
        if not validated:
            position, why = "Flat", "forecast has not passed validation"
        elif abs(f["pred"]) <= cost:
            position, why = "Flat", "expected move is smaller than trading cost"
        else:
            position, why = ("Long" if f["pred"] > 0 else "Short"), "expected move is larger than trading cost"
        rows.append({
            "ticker": a.ticker, "name": a.name, "price": last, "last_bar": bars[bars["ticker"] == a.ticker]["start"].iloc[-1],
            "mentions": p["id"].nunique(), "sentiment": score, "direction": direction(score),
            "telegram_usual": usual_telegram(earlier[earlier["ticker"] == a.ticker]), "by_source": {k: round(v, 2) for k, v in parts.items()},
            "holders": int(p["holder"].fillna(False).astype(bool).sum()),
            "position": position, "why": why, **prices.levels(bars[bars["ticker"] == a.ticker]),
            "opens_session": bool(f["open_bar"]), "pred_return": float(f["pred"]), "pred_price": last * float(np.exp(f["pred"])),
            "low": last * float(np.exp(f["pred"] + lo * f["vol"])), "high": last * float(np.exp(f["pred"] + hi * f["vol"])),
            "p_up": float(stats.norm.cdf(f["pred"] / (errors.std() * f["vol"]))),
        })
    summary = pd.DataFrame(rows).sort_values(["mentions", "sentiment"], ascending=False).reset_index(drop=True)
    return Result(exchange, summary, card, oos, recent, items, bars, placebo_p, validated,
                  {"made_at": now, "source": source, "posts_total": len(posts),
                   "first_post": posts["posted_at"].min(), "alpha": predict.sentiment.alpha,
                   "short_boards": short_boards})
