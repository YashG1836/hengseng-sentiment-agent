"""Predict the return of the next hourly bar, and test it honestly.

Two ridge regressions, one on top of the other:
  stage 1  price features only, trained on about six months of bars;
  stage 2  sentiment features, trained on what stage 1 got wrong.
So the test answers one question directly: does sentiment add anything to price?

Targets are divided by each stock's recent volatility, which lets all five stocks share one model.
"""
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import Ridge

from .features import PRICE, SENTIMENT

ALPHAS = (30, 300, 3000, 30000)


class Stage:
    """Ridge on standardised features. The penalty is picked on the last quarter of the training days."""

    def __init__(self, cols):
        self.cols = cols

    def fit(self, df, target):
        X = df[self.cols].to_numpy()
        self.mean, self.std = X.mean(0), X.std(0) + 1e-9
        X, y = (X - self.mean) / self.std, np.asarray(target)
        days = np.unique(df["date"].to_numpy())
        inner = df["date"].to_numpy() < days[int(len(days) * 0.75)]
        errors = {a: np.mean((y[~inner] - Ridge(alpha=a).fit(X[inner], y[inner]).predict(X[~inner])) ** 2) for a in ALPHAS}
        self.alpha = min(errors, key=errors.get)
        self.model = Ridge(alpha=self.alpha).fit(X, y)
        return self

    def predict(self, df):
        return self.model.predict((df[self.cols].to_numpy() - self.mean) / self.std)


def fit(train):
    """Both stages on `train`. Returns a function that maps rows to (price-only, price+sentiment) returns."""
    z = (train["y"] / train["vol"]).clip(-6, 6)
    price = Stage(PRICE).fit(train, z)
    s = train["has_sentiment"].to_numpy()
    sentiment = Stage(SENTIMENT).fit(train[s], (z - price.predict(train))[s])

    def predict(rows):
        p = price.predict(rows)
        return p * rows["vol"].to_numpy(), (p + sentiment.predict(rows)) * rows["vol"].to_numpy()

    predict.sentiment = sentiment
    return predict


def walk_forward(df, min_days=8):
    """Predict each day with a model trained only on earlier days."""
    days = sorted(df.loc[df["has_sentiment"], "date"].unique())
    out = []
    for day in days[min_days:]:
        test = df[df["date"] == day].copy()
        test["price_only"], test["with_sentiment"] = fit(df[df["date"] < day])(test)
        out.append(test)
    out = pd.concat(out).reset_index(drop=True)
    out["naive"] = 0.0
    return out


def diebold_mariano(e1, e2, days):
    """Is model 1 more accurate than model 2? Squared errors are averaged per day first, because
    bars of the same day and the same market move together. Returns the one-sided p-value."""
    d = pd.Series(np.asarray(e2) ** 2 - np.asarray(e1) ** 2).groupby(np.asarray(days)).mean()
    n = len(d)
    if n < 5 or d.std() == 0:
        return float("nan")
    return float(stats.t.sf(d.mean() / (d.std(ddof=1) / np.sqrt(n)), n - 1))


def hit_rate_interval(hits, days, rounds=2000, seed=0):
    """95% interval for the hit rate, resampling whole days."""
    g = pd.DataFrame({"h": hits, "d": days}).groupby("d")["h"].agg(["sum", "count"]).to_numpy()
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, len(g), (rounds, len(g)))
    rates = g[pick, 0].sum(1) / g[pick, 1].sum(1)
    return tuple(np.percentile(rates, [2.5, 97.5]))


def scorecard(oos):
    rows, y, days = [], oos["y"].to_numpy(), oos["date"].to_numpy()
    moved = y != 0
    for name in ["naive", "price_only", "with_sentiment"]:
        p = oos[name].to_numpy()
        row = {"model": name, "bars": len(y), "days": len(np.unique(days)),
               "mae_pct": 100 * np.mean(np.abs(np.exp(y - p) - 1)), "r2_vs_naive": 1 - np.sum((y - p) ** 2) / np.sum(y ** 2)}
        if name != "naive":
            hits = (np.sign(p) == np.sign(y))[moved]
            lo, hi = hit_rate_interval(hits, days[moved])
            row.update(hit_rate=hits.mean(), hit_lo=lo, hit_hi=hi, p_vs_naive=diebold_mariano(y - p, y, days))
        if name == "with_sentiment":
            row["p_vs_price_only"] = diebold_mariano(y - p, y - oos["price_only"].to_numpy(), days)
        rows.append(row)
    return pd.DataFrame(rows)


def placebo(df, oos, rounds=60, seed=0):
    """Give each day the sentiment of another day and repeat the whole test.

    If real sentiment carries information, it should beat most of these shuffled versions.
    Returns the share of shuffled runs that did at least as well (a p-value).
    """
    rng = np.random.default_rng(seed)
    y = oos["y"].to_numpy()
    real = np.mean((y - oos["with_sentiment"]) ** 2)
    have = df["has_sentiment"].to_numpy()
    days = np.array(sorted(df.loc[have, "date"].unique()))
    df = df.assign(bar=df.groupby(["ticker", "date"]).cumcount())
    values = df[have].set_index(["ticker", "date", "bar"])[SENTIMENT]
    as_good = 0
    for _ in range(rounds):
        swap = dict(zip(days, rng.permutation(days)))
        key = pd.MultiIndex.from_arrays([df["ticker"], df["date"].map(lambda d: swap.get(d, d)), df["bar"]])
        fake = df.copy()
        fake[SENTIMENT] = values.reindex(key).fillna(0).to_numpy()
        as_good += np.mean((y - walk_forward(fake)["with_sentiment"].to_numpy()) ** 2) <= real
    return (as_good + 1) / (rounds + 1)
