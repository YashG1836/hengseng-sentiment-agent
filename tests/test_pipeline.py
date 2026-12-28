"""Run with: python -m pytest -q"""
import numpy as np
import pandas as pd
import pytest

from hengseng import apify, check, config, features, model, news, pipeline, prices, report, sentiment, social
from hengseng.telegram_public import parse_page, to_number

HK, KR = config.HK, config.KR
TENCENT, SAMSUNG = HK.assets[0], KR.assets[0]

# Rows below follow the output examples in the actors' own documentation.
NAVER = {"type": "post", "stockCode": "005930", "postId": "431838499", "url": "https://m.stock.naver.com/x", "title": "이번에도 똑같다.",
         "text": "맨날 똑같은데", "writtenAt": "2026-11-08T15:29:55+09:00", "author": "GOODTIME", "authorProfileId": "28660337077604813",
         "isHolderVerified": True, "views": 30, "likes": 1, "dislikes": 0, "postType": "normal"}
THREAD = {"thread_id": "4126423", "title": "騰訊係咪抄底機會", "content": None, "own_text": None, "author": "someone", "reply_count": 12,
          "like_count": 5, "dislike_count": 2, "created_at": "2026-12-25T10:00:00+00:00"}
REPLY = {"reply_id": "abc", "thread_id": "4126423", "floor": 3, "author": "someone", "content": "quote 我都係咁諗", "own_text": "我都係咁諗",
         "like_count": 1, "dislike_count": 0, "created_at": "2026-12-25T10:05:00+00:00"}


def make_bars(exchange, days=130, seed=0, per_day=6):
    rng, frames = np.random.default_rng(seed), []
    dates = pd.bdate_range(end="2026-12-24", periods=days)
    starts = pd.DatetimeIndex([pd.Timestamp(d.date(), tz=exchange.tz) + pd.Timedelta(hours=10 + h) for d in dates for h in range(per_day)])
    for t in [a.ticker for a in exchange.assets] + [exchange.index]:
        c = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, len(starts))))
        frames.append(pd.DataFrame({"ticker": t, "start": starts.tz_convert("UTC"), "open": c, "high": c * 1.002, "low": c * 0.998, "close": c,
                                    "local": starts, "date": starts.date}))
    return pd.concat(frames, ignore_index=True)


def make_posts(exchange, bars, seed=1, per_day=25):
    rng, end = np.random.default_rng(seed), bars["start"].max()
    n = 45 * per_day
    return pd.concat([pd.DataFrame({"ticker": a.ticker, "source": "Telegram", "posted_at": end - pd.to_timedelta(rng.uniform(0, 45 * 24, n), unit="h"),
                                    "score": rng.uniform(-1, 1, n)}) for a in exchange.assets], ignore_index=True)


def test_every_source_ends_up_in_the_same_columns_and_in_utc():
    tg = {"channelUsername": "jin10data", "postId": "1", "postUrl": "u", "text": "騰訊", "date": "2026-12-25T10:00:00+00:00", "views": 5, "subscriberCount": 9}
    rows = [social.from_telegram(tg, "HK"), social.from_naver(NAVER), social.from_lihkg(THREAD), social.from_lihkg(REPLY)]
    assert all(set(r) == set(social.COLUMNS) for r in rows)
    assert rows[1]["posted_at"] == pd.Timestamp("2026-11-08 06:29:55", tz="UTC")
    assert "GOODTIME" not in str(rows) and "someone" not in str(rows)     # author names are dropped


def test_mentions():
    assert social.mentions("今日騰訊大升", TENCENT) and social.mentions("睇好 700.HK", TENCENT) and social.mentions("(00700) 回購", TENCENT)
    assert not social.mentions("成交 0700 萬股", TENCENT)
    assert not social.mentions("跌破 $700", TENCENT) and social.mentions("$0700 開倉", TENCENT)
    assert social.mentions("삼전 가즈아", SAMSUNG)


def test_links_and_blogs_are_not_mentions_of_naver():
    naver = KR.assets[3]
    assert naver.name == "NAVER" and social.mentions("네이버 실적 발표", naver)
    for text in ["https://n.news.naver.com/article/1", "blog.naver.com/abc 참고", "네이버 블로그에 정리", "NAVER 뉴스"]:
        assert not social.mentions(text, naver)


def test_other_companies_with_a_similar_name_are_left_out():
    hyundai, alibaba = KR.assets[2], HK.assets[1]
    assert social.mentions("현대차 15% 폭등", hyundai) and not social.mentions("현대차증권 리포트", hyundai)
    assert not social.mentions("기업명: 제이티 계약상대 : 삼성전자(주)", SAMSUNG)
    assert not social.mentions("阿里健康(00241)中期少賺12%", alibaba) and not social.mentions("科威特阿里·萨利姆空军基地", alibaba)


def test_only_the_sentence_about_the_stock_is_scored():
    text = "小米集團(01810.HK) 收24元，下跌5%；騰訊(00700.HK) 收353元，上升2%；中芯(00981.HK) 收41元，下跌4%"
    assert sentiment.about(text, ["騰訊"]) == "騰訊(00700.HK) 收353元，上升2%"
    assert sentiment.about("no name here", ["騰訊"]) == "no name here"


def test_naver_board_and_lihkg_thread_give_the_ticker():
    posts = pd.DataFrame([social.from_naver(NAVER)], columns=social.COLUMNS)
    assert social.match_assets(posts, KR)["ticker"].tolist() == ["005930.KS"]
    posts = pd.DataFrame([social.from_lihkg(REPLY, titles={"4126423": THREAD["title"]})], columns=social.COLUMNS)
    assert social.match_assets(posts, HK)["ticker"].tolist() == ["0700.HK"]


def test_telegram_page():
    html = """<div class="tgme_channel_info_counter"><span class="counter_value">1.2K</span> <span class="counter_type">subscribers</span></div>
    <div class="tgme_widget_message" data-post="c/7"><div class="tgme_widget_message_text js-message_text">a<br/>b</div>
    <span class="tgme_reaction"><i>x</i>12</span><span class="tgme_widget_message_views">3.4K</span>
    <a class="tgme_widget_message_date"><time datetime="2026-12-25T18:00:00+08:00"></time></a></div>"""
    row, = parse_page(html, "c")
    assert (row["text"], row["views"], row["reactionCount"], row["subscriberCount"]) == ("a\nb", 3400, 12, 1200)
    assert row["date"] == "2026-12-25T10:00:00+00:00"
    assert to_number("57,500") == 57500 and to_number("") is None


def test_slang_and_text_window():
    assert sentiment.slang_score("오늘 떡상 가즈아", "ko") == 1 and sentiment.slang_score(sentiment.clean("又插水 炒燶", "zh"), "zh") == -1
    long = "x" * 1000 + "하이닉스 좋다" + "y" * 1000
    assert "하이닉스 좋다" in sentiment.around_mention(long, ["하이닉스"])


def test_features_do_not_see_the_future():
    bars = make_bars(HK)
    posts = make_posts(HK, bars)
    table = features.build(bars, posts, HK)
    cut = table["start"].iloc[-200]
    later_posts = posts.assign(score=np.where(posts["posted_at"] > cut - features.DELAY, 9.0, posts["score"]))
    later_bars = bars.assign(close=np.where(bars["start"] >= cut, bars["close"] * 3, bars["close"]))
    changed = features.build(later_bars, later_posts, HK)
    cols = features.PRICE + features.SENTIMENT + ["last_price", "vol"]
    before = table["start"] <= cut
    pd.testing.assert_frame_equal(table.loc[before, cols], changed.loc[before, cols])
    assert not np.allclose(table.loc[~before, "sent_24h"], changed.loc[~before, "sent_24h"])


def test_a_few_hours_of_a_busy_board_do_not_look_like_a_jump_in_attention():
    bars = make_bars(HK)
    posts, now = make_posts(HK, bars).assign(channel="x"), bars["start"].max() + pd.Timedelta(hours=1)
    burst = pd.DataFrame({"ticker": "0700.HK", "source": "Naver", "channel": "board A", "score": 1.0,
                          "posted_at": now - pd.to_timedelta(np.linspace(0.2, 5, 120), unit="h")})
    # The other board reaches back 200 hours. Its oldest post names the busy stock, which must not let the burst in.
    old = burst.assign(ticker="9988.HK", channel="board B", posted_at=now - pd.to_timedelta(np.linspace(0.2, 200, 120), unit="h"))
    old.loc[old.index[-1], "ticker"] = "0700.HK"
    every = pd.concat([posts, burst, old], ignore_index=True)
    kept = every[features.covers_window(every, now)]
    assert set(kept.loc[kept["source"] == "Naver", "channel"]) == {"board B"} and len(kept) == len(posts) + 120
    with_board, without = features.build(bars, kept, HK), features.build(bars, posts, HK)
    pd.testing.assert_series_equal(with_board["buzz"], without["buzz"])        # attention is counted on Telegram only
    assert not np.allclose(with_board["sent_24h"], without["sent_24h"])


def test_training_uses_only_earlier_days(monkeypatch):
    table = features.build(make_bars(HK), make_posts(HK, make_bars(HK)), HK)
    seen, real = [], model.fit
    monkeypatch.setattr(model, "fit", lambda train: seen.append(train["date"].max()) or real(train))
    oos = model.walk_forward(table)
    assert all(a < b for a, b in zip(seen, sorted(oos["date"].unique())))


def test_a_real_signal_is_found_and_noise_is_not():
    bars = make_bars(HK)
    posts = make_posts(HK, bars)
    table = features.build(bars, posts, HK)
    noise = model.scorecard(model.walk_forward(table)).set_index("model").loc["with_sentiment"]
    assert noise["r2_vs_naive"] < 0.01
    planted = table.copy()
    planted["y"] = planted["y"] + 1.5 * planted["vol"] * planted["sent_24h"] / table["sent_24h"].std()
    oos = model.walk_forward(planted)
    found = model.scorecard(oos).set_index("model").loc["with_sentiment"]
    assert found["r2_vs_naive"] > 0.3 and found["p_vs_naive"] < 0.05 and found["p_vs_price_only"] < 0.05
    assert model.placebo(planted, oos, rounds=20) < 0.05


def test_next_bar_row_uses_the_last_close():
    bars = make_bars(HK)
    ahead = features.next_row(bars, make_posts(HK, bars), HK)
    last = bars.groupby("ticker")["close"].last()
    assert len(ahead) == 5 and all(np.isclose(r.last_price, last[r.ticker]) for r in ahead.itertuples())
    assert (ahead["open_bar"] == 1).all()


def test_attention_weight_follows_views_and_ignores_missing_numbers():
    posts = pd.DataFrame({"source": ["Telegram"] * 4 + ["LIHKG"], "views": [1, 1, 40, 1000, None],
                          "likes": [None] * 4 + [3], "replies": [None] * 5})
    w = pipeline.engagement_weight(posts)
    assert w[3] > w[2] > w[0] == w[1] >= 0.3 and w[4] == 1 and w.max() <= 5


def test_levels_surround_the_price():
    b = make_bars(HK)
    for a in HK.assets:
        x = b[b["ticker"] == a.ticker]
        lv = prices.levels(x)
        assert lv["support"] < x["close"].iloc[-1] < lv["resistance"] or 0 in (lv["support_touches"], lv["resistance_touches"])


def test_forecast_log_keeps_the_first_forecast_and_scores_it(tmp_path, monkeypatch):
    monkeypatch.setattr(check, "LOG", tmp_path / "f.csv")
    bars = make_bars(HK)
    last = bars["start"].max()

    class R:
        exchange = HK
        meta = {"made_at": pd.Timestamp("2026-12-24 12:00", tz="UTC"), "source": "direct"}
        summary = pd.DataFrame([{"ticker": "0700.HK", "last_bar": last, "price": 100.0, "pred_price": 101.0, "low": 98.0, "high": 104.0,
                                 "sentiment": 0.2, "position": "Flat"}])
    assert check.save(R) == 1 and check.save(R) == 0
    new = bars[(bars["ticker"] == "0700.HK")].tail(1).assign(start=last + pd.Timedelta(hours=1), close=102.0)
    monkeypatch.setattr(prices, "load_bars", lambda *a, **k: pd.concat([bars, new]))
    s = check.summary(check.resolve())
    assert (s["checked"], s["direction_right"], s["inside_range"]) == (1, 1, 1) and s["mae_pct"] < s["naive_mae_pct"]


def test_aligned_posts_point_to_a_later_bar_and_hold_no_text(tmp_path):
    bars = make_bars(HK)
    t = bars["start"].max()
    posts = pd.DataFrame([{**dict.fromkeys(social.COLUMNS), "id": str(i), "source": "Telegram", "ticker": "0700.HK", "posted_at": when, "score": 0.1, "text": "secret"}
                          for i, when in enumerate([t - pd.Timedelta(minutes=30), t - pd.Timedelta(minutes=2), t + pd.Timedelta(hours=1)])])

    class R:
        exchange, summary = HK, pd.DataFrame([{"ticker": "0700.HK", "by_source": {}, "why": ""}])
    R.posts, R.bars = posts, bars
    report.write_tables([R], tmp_path)
    out = pd.read_csv(tmp_path / "posts_aligned.csv")
    assert pd.Timestamp(out["first_bar_utc"][0]) == t and out["first_bar_utc"].isna().tolist() == [False, True, True]
    assert "secret" not in (tmp_path / "posts_aligned.csv").read_text()


def test_apify_sends_the_spending_limit_and_pays_once(tmp_path, monkeypatch):
    calls = []

    class Reply:
        ok, status_code, text = True, 201, ""

        def __init__(self, data): self.data = data
        def json(self): return self.data

    class Session:
        headers = {}

        def post(self, url, json=None, params=None, timeout=None):
            calls.append((url, params))
            return Reply({"data": {"id": "r", "status": "SUCCEEDED", "defaultDatasetId": "d"}})

        def get(self, url, params=None, timeout=None): return Reply([{"a": 1}])

    monkeypatch.setattr(apify.requests, "Session", Session)
    monkeypatch.setattr(config, "CACHE", tmp_path)
    monkeypatch.setattr(config, "APIFY_TOKEN", "test")
    assert apify.run_actor("u/x", {"q": 1}, 0.5) == [{"a": 1}] == apify.run_actor("u/x", {"q": 1}, 0.5)
    assert len(calls) == 1 and calls[0][0].endswith("/actors/u~x/runs") and calls[0][1] == {"maxTotalChargeUsd": 0.5}
    assert "test" not in "".join(p.read_text() for p in tmp_path.iterdir())     # the token is never written to disk
    monkeypatch.setattr(Session, "get", lambda self, url, params=None, timeout=None: Reply([]))
    assert apify.run_actor("u/x", {"q": 3}, 0.5) == apify.run_actor("u/x", {"q": 3}, 0.5) == []
    assert len(calls) == 3                                                      # an empty answer is not kept, so it is asked again
    monkeypatch.setattr(config, "APIFY_TOKEN", "")
    with pytest.raises(RuntimeError, match="APIFY_TOKEN"):
        apify.run_actor("u/x", {"q": 2}, 0.5)


def test_exa_rows(tmp_path, monkeypatch):
    class Reply:
        def raise_for_status(self): pass
        def json(self): return {"results": [{"title": "T", "url": "u", "publishedDate": pd.Timestamp.now("UTC").isoformat(), "highlights": ["a", "b"]},
                                            {"title": "old", "url": "o", "publishedDate": "2020-01-01T00:00:00.000Z"}, {"title": "no date", "url": "n"}]}
    monkeypatch.setattr(news.requests, "post", lambda *a, **k: Reply())
    monkeypatch.setattr(config, "CACHE", tmp_path)
    monkeypatch.setattr(config, "EXA_API_KEY", "test")
    df = news.collect(HK)
    assert len(df) == 5 and set(df["title"]) == {"T"}       # old and undated pages are left out


def test_tavily_rows_and_dates_without_a_time(tmp_path, monkeypatch):
    day, sent = (pd.Timestamp.now("UTC") - pd.Timedelta(days=2)).normalize(), []

    class Reply:
        def raise_for_status(self): pass
        def json(self): return {"results": [{"title": "date only", "url": "a", "content": "x", "published_date": day.strftime("%Y-%m-%d")},
                                            {"title": "with time", "url": "b", "content": "x", "published_date": (day + pd.Timedelta(hours=9)).isoformat()}]}
    monkeypatch.setattr(news.requests, "post", lambda *a, json=None, **k: sent.append(json) or Reply())
    monkeypatch.setattr(config, "CACHE", tmp_path)
    monkeypatch.setattr(config, "EXA_API_KEY", "")
    monkeypatch.setattr(config, "TAVILY_API_KEY", "test")
    df = news.collect(KR).drop_duplicates("title").set_index("title")
    assert sent[0]["filter_by_published_date"] and "days" not in sent[0]
    assert df.loc["date only", "known_at"] == day + pd.Timedelta(days=1)
    assert df.loc["with time", "known_at"] == day + pd.Timedelta(hours=9)


def test_telegram_runs_share_one_budget(monkeypatch):
    caps = []
    monkeypatch.setattr(social, "run_actor", lambda actor, i, budget, refresh: caps.append(budget) or [{}] * 400)
    social.telegram_apify(HK, "2026-12-19")
    assert caps == sorted(caps, reverse=True) and len(caps) < len(HK.telegram)
    assert caps[0] == config.BUDGET_USD["telegram"] / 2 and min(caps) >= 0.02


def test_budget_fits_the_free_plan():
    assert sum(config.BUDGET_USD.values()) < 5
