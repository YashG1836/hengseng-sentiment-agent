# HengSeng sentiment agent

Collects what retail investors and the news say about 5 Hong Kong and 5 Korean stocks, scores it, lines it up with hourly prices,
and forecasts the close of the next hourly bar (n+1). Each run writes an HTML report, `summary.csv` (one row per stock) and `posts_aligned.csv` (each post with the first bar that could use it) to `reports/`.

Student project. Not investment advice.

## What it covers

| | Hong Kong (HKEX) | Korea (KRX) |
|---|---|---|
| Stocks | Tencent, Alibaba, Meituan, Xiaomi, SMIC | Samsung Electronics, SK hynix, Hyundai Motor, NAVER, LG Energy Solution |
| Social source 1 | LIHKG threads and replies | Naver stock boards |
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
4. **Align** (`features.py`). Each hourly bar sees only posts published at least 5 minutes before it starts. News that has a date but no time counts only from the next day. Views and likes are not used in the model: they are counted at scraping time, so they contain information from later. They only weight the sentiment shown in the report.
5. **Forecast** (`model.py`). A ridge regression on price features, then a second one that lets sentiment correct it. The target is the return from the previous close.
6. **Validate** (`model.py`). Walk-forward by day: every day is forecast by a model that saw only earlier days.
7. **Position** (`pipeline.py`). Long or Short only if sentiment passes three tests at 5% (against no change, against price only, against shuffled sentiment) and the expected move is larger than the trading cost. Otherwise Flat.
8. **Check** (`check.py`). Each forecast is saved in `data/forecasts.csv` before the bar happens and never changed. `run.py check` fills in the real price.

## Results

Test run of 29 Dec 2026, Telegram only (no Apify key yet), 45 days of posts. Every number is on days the model had not seen.

| | Hong Kong | Korea |
|---|---|---|
| Hourly bars, days | 640, 19 | 570, 19 |
| Average error: no change / price only / with sentiment | 0.597% / 0.596% / 0.616% | 0.871% / 0.869% / 0.880% |
| Direction right, with sentiment (95% range) | 53.7% (49.0% to 58.4%) | 54.7% (48.6% to 60.7%) |
| p-value: against no change / price only / shuffled sentiment | 0.64 / 0.72 / 0.69 | 0.86 / 0.87 / 0.93 |

**Sentiment did not improve the next-hour forecast in this test, so every position is Flat.** The tests in `tests/` plant a real signal in made-up data and check that the same code finds it, so the method can detect one.

Sentiment scorer: compared with 80 posts from the last 10 days that were not used to improve it (40 per language).

| | Same class (positive, neutral, negative) | Opposite sign |
|---|---|---|
| Chinese | 75% | 0% |
| Korean | 52% | 5% |

The reference labels were made by an LLM that could not see the scores, not by human annotators. The usual Korean mistake is scoring a neutral post as positive.
Three small fixes to stock matching and the slang list came after this measurement. Check it with `python -m hengseng.labels score`.

## Limits

- Naver boards are very busy. The run takes the newest 120 posts per stock, which can cover hours rather than days.
- Before the 10-day window, only Telegram has history. The model is therefore validated mostly on Telegram.
- Yahoo's last hourly bar for Korea starts at 14:00, so the last half hour of the session is missing.
- Telegram, LIHKG and Naver do not show reposts, and only Telegram shows a follower count (of the channel).
- About 20 unseen days is short. A small real effect could be missed.
- Many Telegram posts report a price move that already happened. That explains the past more than the next bar.
- LIHKG, Naver and Telegram users are not a fair sample of all investors.
