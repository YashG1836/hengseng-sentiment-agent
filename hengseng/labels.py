"""Check the sentiment scorer against reference labels.

  python -m hengseng.labels sample   write data/label_sample.jsonl (not in git): posts without their score
  python -m hengseng.labels score    compare the labels in data/ with the scorer

data/sentiment_labels.csv was used to improve the scorer. Two files were labelled afterwards and only used to measure it:
data/sentiment_labels_test.csv (Telegram) and data/sentiment_labels_naver.csv (Naver boards, read from data/cache).
All were labelled by an LLM that could not see the scores, not by people.

Labels: 1 good news for this stock, 0 neutral or not about its price, -1 bad news.
"""
import json
import sys

import numpy as np
import pandas as pd

from . import config, sentiment, social

SAMPLE, LABELS = config.CACHE / "label_sample.jsonl", config.DATA / "sentiment_labels.csv"
TESTS = [config.DATA / "sentiment_labels_test.csv", config.DATA / "sentiment_labels_naver.csv"]
PER_LANGUAGE = 40


def cached_naver():
    """Naver posts of earlier runs. Reads the cache only, so it never costs anything."""
    items = [r for f in config.CACHE.glob("apify_naver-*.json") for r in json.loads(f.read_text())["items"]]
    return social.match_assets(pd.DataFrame([social.from_naver(r) for r in items], columns=social.COLUMNS), config.KR)


def posts_with_scores(naver=False):
    frames = []
    for e in config.EXCHANGES.values():
        p = social.collect(e, "direct")
        if naver and e.key == "KR":
            p = pd.concat([p, cached_naver()], ignore_index=True)
        words = {a.ticker: list(a.aliases) for a in e.assets}
        names = [words[t] for t in p["ticker"]]
        p["shown"] = [sentiment.around_mention(sentiment.clean(t, "ko"), w) for t, w in zip(p["text"], names)]
        p["score"] = sentiment.score(p["text"].tolist(), e.lang, names)
        frames.append(p.assign(lang=e.lang))
    return pd.concat(frames)


def sample():
    p = posts_with_scores()
    if LABELS.exists():
        p = p[~p["id"].isin(pd.read_csv(LABELS)["id"])]
    p = p[p["posted_at"] > p["posted_at"].max() - pd.Timedelta(days=config.SOCIAL_DAYS)]
    rows = pd.concat([g.sample(min(PER_LANGUAGE, len(g)), random_state=11) for _, g in p.groupby("lang")])
    with SAMPLE.open("w") as f:
        for r in rows.to_dict("records"):
            f.write(json.dumps({"id": r["id"], "ticker": r["ticker"], "lang": r["lang"], "text": r["shown"]}, ensure_ascii=False) + "\n")
    print(len(rows), "posts written to", SAMPLE)


def score():
    scored = posts_with_scores(naver=True)[["id", "ticker", "score"]].drop_duplicates(["id", "ticker"])
    for path in (LABELS, *TESTS):
        if not path.exists():
            continue
        lab = pd.read_csv(path).drop(columns="score", errors="ignore").merge(scored, on=["id", "ticker"])
        lab["score"] = lab["score"].round(3)
        if lab.empty:
            print(f"{path.stem}: none of these posts is in the cache any more")
        for lang, g in lab.groupby("lang"):
            guess = np.where(g["score"] > 0.33, 1, np.where(g["score"] < -0.33, -1, 0))
            both = (guess != 0) & (g["label"] != 0)
            print(f"{path.stem} {lang}: {len(g)} posts, same class {np.mean(guess == g['label']):.0%}, "
                  f"opposite sign {np.mean(guess * g['label'] < 0):.0%}, correlation {np.corrcoef(g['score'], g['label'])[0, 1]:.2f}, "
                  f"sign right when both take a side {np.mean((guess == g['label'])[both]):.0%} of {both.sum()}")


if __name__ == "__main__":
    {"sample": sample, "score": score}[sys.argv[1]]()
