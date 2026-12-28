"""Read public Telegram channels from their web preview (t.me/s/<channel>).

This is the no-token path. It returns the same rows as the Apify actor, so the pipeline can be
tried without spending Apify credit, and it is also used for the longer validation window.
"""
import re
import time
from datetime import datetime, timedelta, timezone

import requests
from bs4 import BeautifulSoup

HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; hengseng-sentiment/1.0)"}


def to_number(text):
    """'1.2K' -> 1200, '57.5K' -> 57500, '3M' -> 3000000. None when there is no number."""
    m = re.match(r"\s*([\d.,]+)\s*([KM]?)", text or "")
    if not m:
        return None
    value = float(m.group(1).replace(",", ""))
    return int(round(value * {"": 1, "K": 1_000, "M": 1_000_000}[m.group(2)]))


def parse_page(html, channel):
    soup = BeautifulSoup(html, "html.parser")
    followers = None
    for box in soup.select(".tgme_channel_info_counter"):
        if "subscriber" in box.get_text():
            followers = to_number(box.select_one(".counter_value").get_text())
    if followers is None and (extra := soup.select_one(".tgme_header_counter")):
        followers = to_number(extra.get_text())
    rows = []
    for msg in soup.select(".tgme_widget_message[data-post]"):
        when = msg.select_one("a.tgme_widget_message_date time[datetime]")
        body = msg.select_one(".tgme_widget_message_text.js-message_text")
        if when is None:
            continue
        for br in (body.select("br") if body else []):
            br.replace_with("\n")
        views = msg.select_one(".tgme_widget_message_views")
        reactions = [to_number(re.sub(r"^[^\d]*", "", r.get_text())) or 0 for r in msg.select(".tgme_reaction")]
        post_id = msg["data-post"].split("/")[-1]
        rows.append({
            "channelUsername": channel, "postId": post_id, "postUrl": f"https://t.me/{channel}/{post_id}",
            "text": body.get_text().strip() if body else "",
            "date": datetime.fromisoformat(when["datetime"]).astimezone(timezone.utc).isoformat(),
            "views": to_number(views.get_text()) if views else None,
            "reactionCount": sum(reactions), "subscriberCount": followers,
        })
    return rows


def fetch_channel(channel, days, pause=0.3, max_pages=700):
    since = (datetime.now(timezone.utc) - timedelta(days=days)).isoformat()
    session, rows, before = requests.Session(), {}, None
    session.headers.update(HEADERS)
    for _ in range(max_pages):
        for attempt in range(4):
            try:
                r = session.get(f"https://t.me/s/{channel}", params={"before": before} if before else None, timeout=20)
                if r.status_code == 200:
                    break
            except requests.RequestException:
                r = None
            time.sleep(2 * (attempt + 1))
        else:
            raise RuntimeError(f"t.me did not answer for {channel}")
        page = parse_page(r.text, channel)
        fresh = [p for p in page if p["postId"] not in rows]
        rows.update({p["postId"]: p for p in fresh})
        if not fresh or min(p["date"] for p in page) < since:
            break
        before = min(int(p["postId"]) for p in page)
        time.sleep(pause)
    else:
        print(f"  warning: {channel} has more posts than {max_pages} pages, so its history is cut short")
    followers = next((p["subscriberCount"] for p in rows.values() if p["subscriberCount"]), None)
    out = [dict(p, subscriberCount=p["subscriberCount"] or followers) for p in rows.values() if p["date"] >= since]
    return sorted(out, key=lambda p: p["date"])
