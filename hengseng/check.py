"""Keep every n+1 forecast, and fill in what really happened once the bar has closed."""
import numpy as np
import pandas as pd

from . import config, prices

LOG = config.DATA / "forecasts.csv"


def save(result):
    s = result.summary
    new = pd.DataFrame({
        "made_at": result.meta["made_at"].isoformat(timespec="seconds"), "source": result.meta["source"], "exchange": result.exchange.key,
        "ticker": s["ticker"], "last_bar": s["last_bar"].map(lambda t: t.isoformat()), "last_price": s["price"],
        "pred_price": s["pred_price"], "low": s["low"], "high": s["high"], "sentiment": s["sentiment"],
        "position": s["position"], "actual": np.nan, "actual_bar": ""})
    old = pd.read_csv(LOG, dtype={"actual_bar": str}) if LOG.exists() else new.iloc[:0]
    # One forecast per ticker, bar and data source. A forecast that was already saved is never replaced.
    done = set(zip(old["ticker"], old["last_bar"], old["source"]))
    new = new[[k not in done for k in zip(new["ticker"], new["last_bar"], new["source"])]]
    LOG.parent.mkdir(parents=True, exist_ok=True)
    (pd.concat([old, new]) if len(old) else new).to_csv(LOG, index=False)
    return len(new)


def resolve():
    log = pd.read_csv(LOG, dtype={"actual_bar": str})
    for key, ex in config.EXCHANGES.items():
        todo = log.index[(log["exchange"] == key) & log["actual"].isna()]
        if not len(todo):
            continue
        bars = prices.load_bars(ex, refresh=True, days=30)
        for i in todo:
            later = bars[(bars["ticker"] == log.at[i, "ticker"]) & (bars["start"] > pd.Timestamp(log.at[i, "last_bar"]))]
            if len(later):
                log.at[i, "actual"], log.at[i, "actual_bar"] = later["close"].iloc[0], later["start"].iloc[0].isoformat()
    log.to_csv(LOG, index=False)
    return log


def summary(log):
    d = log.dropna(subset=["actual"])
    if d.empty:
        return None
    moved = d[d["actual"] != d["last_price"]]
    return {"checked": len(d), "waiting": len(log) - len(d),
            "mae_pct": 100 * float((d["pred_price"] / d["actual"] - 1).abs().mean()),
            "naive_mae_pct": 100 * float((d["last_price"] / d["actual"] - 1).abs().mean()),
            "direction_right": int((np.sign(moved["pred_price"] - moved["last_price"]) == np.sign(moved["actual"] - moved["last_price"])).sum()),
            "direction_total": len(moved), "inside_range": int(((d["actual"] >= d["low"]) & (d["actual"] <= d["high"])).sum())}
