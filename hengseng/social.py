"""Collect posts, turn every source into the same columns, and match posts to assets."""
import json
import re
from datetime import datetime, timedelta, timezone

import pandas as pd

from . import config
from .apify import run_actor
from .telegram_public import fetch_channel

COLUMNS = ["id", "exchange", "source", "channel", "url", "posted_at", "text", "likes", "dislikes",
           "replies", "views", "followers", "holder"]


def utc(value):
    ts = pd.Timestamp(value)
    return ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")


# ---------- one function per source: raw row -> common columns ----------
# Author names and profile IDs are dropped here on purpose. The pipeline does not need them.

def from_telegram(row, exchange):
    return dict(id=f"tg:{row['channelUsername']}/{row['postId']}", exchange=exchange, source="Telegram",
                channel=row["channelUsername"], url=row["postUrl"],
                posted_at=utc(row.get("date") or row.get("postedAt") or row.get("timestamp")),
                text=row.get("text") or "", likes=row.get("reactionCount"), dislikes=None,
                replies=row.get("replyCount"), views=row.get("views"),
                followers=row.get("subscriberCount") or row.get("channelSubscriberCount"), holder=None)


def from_naver(row, exchange="KR"):
    return dict(id=f"nv:{row['postId']}", exchange=exchange, source="Naver", channel=f"board {row['stockCode']}",
                url=row["url"], posted_at=utc(row["writtenAt"]),
                text=f"{row.get('title') or ''}\n{row.get('text') or ''}".strip(), likes=row.get("likes"),
                dislikes=row.get("dislikes"), replies=None, views=row.get("views"), followers=None,
                holder=bool(row.get("isHolderVerified")))


def from_lihkg(row, exchange="HK", titles=None):
    is_reply = bool(row.get("reply_id"))
    text = row.get("own_text") or row.get("content") or ("" if is_reply else row.get("title")) or ""
    if not is_reply and row.get("title") and row["title"] not in text:
        text = f"{row['title']}\n{text}".strip()
    thread = str(row["thread_id"])
    return dict(id=f"lk:{thread}/{row['reply_id'] if is_reply else 0}", exchange=exchange, source="LIHKG",
                channel=(titles or {}).get(thread, ""), url=f"https://lihkg.com/thread/{thread}",
                posted_at=utc(row["created_at"]), text=text, likes=row.get("like_count"),
                dislikes=row.get("dislike_count"), replies=row.get("reply_count"), views=None,
                followers=None, holder=None)


# ---------- mentions ----------

def mentions(text, asset):
    """Company names match anywhere. Codes must look like a stock code: 700.HK, $0700, #0700 or (00700)."""
    text = re.sub(r"https?://\S+|\b[\w.]+\.(?:com|net|kr|me)/\S*|@\w+", " ", text)     # links often contain "naver"
    text = re.sub(r"계약\s*상대방?\s*[:：]\s*\S+", " ", text)      # a supplier's filing that names its customer
    if asset.not_about:
        text = re.sub(asset.not_about, " ", text, flags=re.I)
    if any(a.lower() in text.lower() for a in asset.aliases):
        return True
    full = "|".join(c for c in asset.codes if len(c) >= 4)      # "$700" alone could be a price
    short = "|".join(asset.codes)
    return bool(re.search(rf"[$#(（]\s*(?:{full})(?!\d)|(?<!\d)(?:{short})\.(?:HK|KS|KQ)\b", text, re.I))


def match_assets(posts, exchange):
    """One row per (post, asset). Naver boards belong to one stock, and LIHKG replies follow their thread."""
    rows = []
    for post in posts.to_dict("records"):
        board = post["channel"].removeprefix("board ") if post["source"] == "Naver" else None
        hits = [a for a in exchange.assets if (board and a.ticker.startswith(board)) or mentions(post["text"], a)]
        if not hits and post["source"] == "LIHKG":
            hits = [a for a in exchange.assets if mentions(post["channel"], a)]
        rows += [dict(post, ticker=a.ticker, n_assets=len(hits)) for a in hits]
    return pd.DataFrame(rows, columns=COLUMNS + ["ticker", "n_assets"])


# ---------- collection ----------

def telegram_apify(exchange, since, refresh=False):
    """Several short runs. Each one may spend only what the earlier ones left of the budget."""
    words = [w for a in exchange.assets for w in a.aliases]
    size, left, rows = config.TELEGRAM_CHANNELS_PER_RUN[exchange.key], config.BUDGET_USD["telegram"] / 2, []
    for i in range(0, len(exchange.telegram), size):
        got = run_actor(config.ACTORS["telegram"], {
            "channels": list(exchange.telegram[i:i + size]), "keywords": words, "sinceDate": since, "maxPosts": 2000,
            "maxPagesPerChannel": 150, "includeCommentCount": False, "includeMedia": False, "runTimeSecs": 285,
        }, round(left, 3), refresh)
        rows += got
        left -= config.TELEGRAM_PRICE_USD["start"] + config.TELEGRAM_PRICE_USD["post"] * len(got)
        if left < 0.02:
            print(f"  warning: the Telegram budget is used up after {i + size} of {len(exchange.telegram)} channels")
            break
    return rows


def collect_apify(exchange, days, refresh=False):
    since = (datetime.now(timezone.utc) - timedelta(days=days)).strftime("%Y-%m-%d")
    rows = [from_telegram(r, exchange.key) for r in telegram_apify(exchange, since, refresh) if r.get("postId")]

    if exchange.key == "KR":
        raw = run_actor(config.ACTORS["naver"], {
            "stocks": [a.ticker.split(".")[0] for a in exchange.assets], "dateFrom": since,
            "maxResults": config.NAVER_POSTS_PER_STOCK}, config.BUDGET_USD["naver"], refresh)
        # Naver writes automatic price alerts into the boards. They are not opinions.
        rows += [from_naver(r) for r in raw if r.get("type") == "post" and r.get("postType") == "normal"]

    if exchange.key == "HK":
        threads = run_actor(config.ACTORS["lihkg"], {
            "mode": "search", "keywords": [w for a in exchange.assets for w in (*a.aliases, a.codes[0])],
            "order": "desc_reply_time", "dateFrom": since, "maxItems": config.LIHKG_THREADS_PER_KEYWORD},
            config.BUDGET_USD["lihkg_search"], refresh)
        titles = {str(t["thread_id"]): t.get("title") or "" for t in threads if t.get("thread_id")}
        rows += [from_lihkg(t, titles=titles) for t in threads if t.get("created_at")]
        about = [t for t in threads if any(mentions(t.get("title") or "", a) for a in exchange.assets)]
        busiest = sorted(about, key=lambda t: (t.get("created_at") or "") >= since and (t.get("reply_count") or 0), reverse=True)
        ids = list(dict.fromkeys(str(t["thread_id"]) for t in busiest))[:config.LIHKG_THREADS_TO_OPEN]
        if ids:
            replies = run_actor(config.ACTORS["lihkg"], {
                "mode": "thread", "threadIds": ids, "maxItems": len(ids),
                "maxReplies": config.LIHKG_REPLIES_PER_THREAD}, config.BUDGET_USD["lihkg_threads"], refresh)
            if not replies:
                print("  warning: LIHKG refused to open the threads, so only their titles are used")
            rows += [from_lihkg(r, titles=titles) for r in replies if r.get("created_at")]
    return rows


def collect_direct(exchange, days, refresh=False):
    rows = []
    for channel in exchange.telegram:
        cache = config.CACHE / f"telegram_direct_{channel}.json"
        if refresh or not cache.exists():
            config.CACHE.mkdir(parents=True, exist_ok=True)
            cache.write_text(json.dumps(fetch_channel(channel, days), ensure_ascii=False))
        rows += [from_telegram(r, exchange.key) for r in json.loads(cache.read_text())]
    return rows


def collect(exchange, source="apify", refresh=False):
    """Apify supplies the 10-day window of the brief. The longer Telegram history is only for validation."""
    rows = collect_direct(exchange, config.HISTORY_DAYS, refresh)
    if source == "apify":
        rows += collect_apify(exchange, config.SOCIAL_DAYS, refresh)
    posts = pd.DataFrame(rows, columns=COLUMNS)
    posts["posted_at"] = pd.to_datetime(posts["posted_at"], utc=True)
    posts = posts[posts["text"].str.strip() != ""].drop_duplicates("id", keep="last")
    posts = posts[posts["posted_at"] >= pd.Timestamp.now("UTC") - pd.Timedelta(days=config.HISTORY_DAYS)]
    # The same wire story is often re-posted by several channels, so keep the first copy only.
    norm = posts["text"].str.replace(r"https?://\S+|\W+", "", regex=True).str[:160]
    posts = posts.assign(_n=norm).sort_values("posted_at")
    posts = posts[(posts["_n"].str.len() < 25) | ~posts.duplicated("_n")].drop(columns="_n")
    return match_assets(posts, exchange).reset_index(drop=True)
