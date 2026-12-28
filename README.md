# HengSeng sentiment agent

Collects what retail investors and the news say about 5 Hong Kong and 5 Korean stocks, scores it, lines it up with hourly prices,
and forecasts the close of the next hourly bar (n+1). Each run writes an HTML report, `summary.csv` (one row per stock) and `posts_aligned.csv` (each post with the first bar that could use it) to `reports/`.

Student project. Not investment advice.

## What it covers

| | Hong Kong (HKEX) | Korea (KRX) |
|---|---|---|
| Stocks | Tencent, Alibaba, Meituan, Xiaomi, SMIC | Samsung Electronics, SK hynix, Hyundai Motor, NAVER, LG Energy Solution |
| Social source 1 | LIHKG (thread search, and replies when LIHKG allows it) | Naver stock boards, newest 120 posts per stock |
| Social source 2 | public Telegram finance channels (5) | public Telegram finance channels (16) |
| News | Exa, or Tavily if there is no Exa key | same |
| Prices | hourly bars from Yahoo Finance | same |

Apify actors:

- `claude_code_reviewer/lihkg-scraper-en`
- `hgservices/naver-stock-discussion-scraper`
- `fetch_cat/telegram-channel-posts-scraper`

Every run has a spending limit per actor. Together they stay under $4.45, so a run fits in Apify's free $5 a month.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env          # then put your Apify token and your Exa or Tavily key in .env
python run.py plan            # what will be scraped, and the most it can cost
python run.py report          # writes reports/report.html
python run.py check           # after the next bar closes: were the forecasts right?
```

`python run.py report --source direct` works without any key. It reads only the public Telegram pages.
Tests: `python -m pytest -q`.

## How it works

1. **Collect** (`social.py`, `news.py`). Posts from all sources get the same columns: UTC time, text, views, likes, replies, followers. Author names are dropped. Scraped text stays in `data/cache`, which is not in git.
2. **Match** (`social.py`). A post counts for a stock if it uses its name or its code written as a code (`700.HK`, `$0700`). Links, "Naver blog" and similar names such as Hyundai Motor Securities are left out.
3. **Score** (`sentiment.py`). A finance BERT for each language plus a short list of trading slang, from -1 to +1. Only the sentences that name the stock are scored, because one round-up often covers many stocks.
4. **Align** (`features.py`). Each hourly bar sees only posts published at least 5 minutes before it starts. News that has a date but no time counts only from the next day. Views and likes are not used in the model: they are counted at scraping time, so they contain information from later. They only weight the sentiment shown in the report. A Naver board counts for the model only if its posts reach back 5 days, because a few hours of a busy board would look like a sudden jump in attention.
5. **Forecast** (`model.py`). A ridge regression on price features, then a second one that lets sentiment correct it. The target is the return from the previous close.
6. **Validate** (`model.py`). Walk-forward by day: every day is forecast by a model that saw only earlier days.
7. **Position** (`pipeline.py`). Long or Short only if sentiment passes three tests at 5% (against no change, against price only, against shuffled sentiment) and the expected move is larger than the trading cost. Otherwise Flat.
8. **Check** (`check.py`). Each forecast is saved in `data/forecasts.csv` before the bar happens and never changed. `run.py check` fills in the real price.

## Results

Full run of 29 Dec 2026 (UTC 28 Dec, 20:30) with all three Apify actors and Exa. It used 1,176 matched mentions from the last 10 days, 100 news articles and 45 days of Telegram history, and cost about $2 of Apify credit. Every number below is on days the model had not seen.

| | Hong Kong | Korea |
|---|---|---|
| Posts in the last 10 days | Telegram 141, LIHKG 9 | Naver 592, Telegram 224 |
| Hourly bars, days | 640, 19 | 570, 19 |
| Average error: no change / price only / with sentiment | 0.597% / 0.596% / 0.616% | 0.871% / 0.869% / 0.880% |
| Direction right, with sentiment (95% range) | 53.5% (48.6% to 58.3%) | 54.7% (48.5% to 60.5%) |
| p-value: against no change / price only / shuffled sentiment | 0.63 / 0.71 / 0.69 | 0.86 / 0.87 / 0.97 |

**Sentiment did not improve the next-hour forecast in this test, so every position is Flat.** The tests in `tests/` plant a real signal in made-up data and check that the same code finds it, so the method can detect one.

What the current sentiment says is still useful as a description: SMIC is the most negative stock (-0.45), LG Energy Solution the most positive (+0.23). On Naver, retail posts are close to neutral or slightly negative for all five Korean stocks, while Telegram channels are clearly positive.

Sentiment scorer, compared with posts that were not used to improve it:

| | Posts | Same class (positive, neutral, negative) | Opposite sign |
|---|---|---|---|
| Chinese, Telegram | 39 | 74% | 0% |
| Korean, Telegram | 36 | 56% | 3% |
| Korean, Naver boards | 40 | 55% | 5% |

The reference labels were made by an LLM that could not see the scores, not by human annotators. The scorer rarely gets the sign wrong, but it misses much of the slang and sarcasm on Naver and calls it neutral. Repeat it with `python -m hengseng.labels score`; posts that have left the 45-day window drop out of the count.

## Limits

- Naver boards are very busy. The newest 120 posts covered about 5 hours for Samsung and SK hynix, and 10 days only for LG Energy Solution. The full 10 days would cost far more than the free credit. Running the report several times a day would build that history over time.
- LIHKG refused every request to open a thread in this run, so Hong Kong has only thread titles from there. The code tries again on each run.
- Before the 10-day window, only Telegram has history. The model is therefore tested mostly on Telegram.
- Yahoo's last hourly bar for Korea starts at 14:00, so the last half hour of the session is missing.
- Telegram, LIHKG and Naver do not show reposts, and only Telegram shows a follower count (of the channel).
- About 20 unseen days is short. A small real effect could be missed.
- Many Telegram posts report a price move that already happened. That explains the past more than the next bar.
- LIHKG, Naver and Telegram users are not a fair sample of all investors.
