"""Write the visual report: one self-contained HTML file, no external scripts."""
import html
import json

import numpy as np
import pandas as pd

from . import check, config, features

MODEL_NAMES = {"naive": "No change (last price)", "price_only": "Price only", "with_sentiment": "Price + sentiment"}


def money(value, exchange):
    return f"{exchange.currency}{value:,.0f}" if value >= 1000 else f"{exchange.currency}{value:,.2f}"


def chart_data(result, row):
    """One ticker over the social window: closes, daily sentiment on the same axis, levels, and the n+1 forecast."""
    bars = result.bars[result.bars["ticker"] == row["ticker"]]
    since = (result.meta["made_at"] - pd.Timedelta(days=config.SOCIAL_DAYS)).tz_convert(result.exchange.tz).date()
    days = sorted(d for d in bars["date"].unique() if d >= since)
    bars = bars[bars["date"].isin(days)].reset_index(drop=True)
    posts = result.posts[result.posts["ticker"] == row["ticker"]]
    local = posts["posted_at"].dt.tz_convert(result.exchange.tz)
    close = 16 if result.exchange.key == "HK" else 15.5
    # A post after the close, or on a day without trading, belongs to the next session.
    shown = (local + pd.Timedelta(hours=24 - close)).dt.date
    slot = np.searchsorted(np.array(days), shown.to_numpy(), side="left") if len(posts) else np.array([], int)
    sessions = []
    for i, d in enumerate(days):
        g, idx = posts[slot == i], bars.index[bars["date"] == d]
        sessions.append({"day": d.strftime("%d %b"), "from": int(idx[0]), "to": int(idx[-1]), "n": int(len(g)),
                         "score": round(float(np.average(g["score"], weights=g["weight"])), 3) if len(g) else None})
    return {"name": row["name"], "currency": result.exchange.currency, "close": [round(float(c), 4) for c in bars["close"]],
            "time": [t.strftime("%d %b %H:%M") for t in bars["local"]], "sessions": sessions,
            "support": row["support"], "resistance": row["resistance"], "pred": row["pred_price"], "low": row["low"], "high": row["high"]}


def verdict(result):
    m = result.scorecard.set_index("model").loc["with_sentiment"]
    test = (f"{int(m['bars']):,} hourly bars on {int(m['days'])} unseen days: direction right {m['hit_rate']:.1%} of the time "
            f"(95% range {m['hit_lo']:.1%} to {m['hit_hi']:.1%}), squared error {abs(m['r2_vs_naive']):.2%} "
            f"{'lower' if m['r2_vs_naive'] > 0 else 'higher'} than assuming no change.")
    if result.validated:
        return "Sentiment added information in this test.", test
    return "Sentiment did not add proven information in this test, so every position is Flat.", test


def summary_table(result):
    e, out = result.exchange, []
    for r in result.summary.to_dict("records"):
        move = 100 * (r["pred_price"] / r["price"] - 1)
        out.append(f"""<tr data-mentions="{r['mentions']}" data-sentiment="{r['sentiment']:.4f}">
<th scope="row">{html.escape(r['name'])}<small>{r['ticker']}</small></th>
<td class="n">{money(r['price'], e)}</td><td class="n">{r['mentions']:,}</td>
<td class="n">{r['sentiment']:+.2f}</td><td><span class="tag {r['direction'].lower()}">{r['direction']}</span></td>
<td title="{r['why']}">{r['position']}</td>
<td class="n">{money(r['support'], e)}</td><td class="n">{money(r['resistance'], e)}</td>
<td class="n">{money(r['pred_price'], e)} <small>{move:+.2f}%</small></td>
<td class="n">{money(r['low'], e)} to {money(r['high'], e)}</td></tr>""")
    return f"""<div class="scroll"><table class="summary"><thead><tr><th>Asset</th><th class="n">Price</th><th class="n">Mentions</th>
<th class="n">Sentiment</th><th>Direction</th><th>Position</th><th class="n">Support</th><th class="n">Resistance</th>
<th class="n">Forecast n+1</th><th class="n">80% range</th></tr></thead><tbody>{''.join(out)}</tbody></table></div>"""


def top_posts(result, ticker, n=3):
    p = result.posts[(result.posts["ticker"] == ticker) & (result.posts["n_assets"] <= 2)]
    p = p.sort_values("weight", ascending=False).drop_duplicates("id").head(n)
    items = []
    for r in p.to_dict("records"):
        text = " ".join(r["text"].split())
        text = text[:90] + ("…" if len(text) > 90 else "")
        reach = f", {int(r['views']):,} views" if pd.notna(r["views"]) else ""
        items.append(f"<li><a href=\"{html.escape(r['url'])}\" rel=\"noopener\">{html.escape(text)}</a>"
                     f"<small>{r['source']}{reach}, score {r['score']:+.2f}</small></li>")
    return f"<ol class='posts'>{''.join(items)}</ol>" if items else "<p class='muted'>No posts in the window.</p>"


def card(result, r):
    usual = f" (usually {r['telegram_usual']:+.2f})" if pd.notna(r["telegram_usual"]) else ""
    by = ", ".join(f"{k} {v:+.2f}{usual if k == 'Telegram' else ''}" for k, v in r["by_source"].items()) or "none"
    holders = f" {r['holders']} posts came from verified holders." if r["holders"] else ""
    return f"""<article class="card" data-mentions="{r['mentions']}" data-sentiment="{r['sentiment']:.4f}">
<h4>{html.escape(r['name'])} <small>{r['ticker']}</small></h4>
<div class="chart price" data-chart='{html.escape(json.dumps(chart_data(result, r), ensure_ascii=False), quote=True)}'></div>
<p class="muted">Sentiment by source: {by}.{holders}</p>
<details><summary>Posts that got the most attention</summary>{top_posts(result, r['ticker'])}</details></article>"""


def validation_table(result):
    rows = []
    for m in result.scorecard.to_dict("records"):
        hit = f"{m['hit_rate']:.1%} <small>({m['hit_lo']:.1%} to {m['hit_hi']:.1%})</small>" if pd.notna(m.get("hit_rate")) else "n/a"
        p = f"{m['p_vs_naive']:.2f}" if pd.notna(m.get("p_vs_naive")) else "n/a"
        rows.append(f"<tr><th scope='row'>{MODEL_NAMES[m['model']]}</th><td class='n'>{m['mae_pct']:.3f}%</td>"
                    f"<td class='n'>{m['r2_vs_naive']:+.2%}</td><td class='n'>{hit}</td><td class='n'>{p}</td></tr>")
    m = result.scorecard.set_index("model").loc["with_sentiment"]
    return f"""<div class="scroll"><table><thead><tr><th>Model</th><th class="n">Average error</th><th class="n">Gain over no change</th>
<th class="n">Direction right (95% range)</th><th class="n">p-value against no change</th></tr></thead><tbody>{''.join(rows)}</tbody></table></div>
<p class="muted">Two more tests for the sentiment part: p = {m['p_vs_price_only']:.2f} against price only, and p = {result.placebo_p:.2f}
against shuffled sentiment. A position needs all three p-values below 0.05.</p>"""


def coverage_note(result):
    """Say which posts the forecast could not use, and what LIHKG did not give."""
    notes, posts = [], result.posts
    short = [a.name for a in result.exchange.assets if a.ticker.split(".")[0] in result.meta.get("short_boards", [])]
    if short:
        notes.append(f"The newest {config.NAVER_POSTS_PER_STOCK} Naver posts for {', '.join(short)} cover less than 5 days, "
                     "so they count in the current sentiment but not in the forecast, and the real number of mentions is higher.")
    lihkg = posts[posts["source"] == "LIHKG"]
    if len(lihkg) and lihkg["id"].str.endswith("/0").all():
        notes.append("LIHKG did not let the scraper open threads in this run, so only thread titles were read.")
    return f"<p class='muted'>{' '.join(notes)}</p>" if notes else ""


def section(result):
    head, detail = verdict(result)
    e, made = result.exchange, result.meta["made_at"].tz_convert(result.exchange.tz)
    ranking = [{"name": r["name"], "mentions": r["mentions"], "sentiment": r["sentiment"]} for r in result.summary.to_dict("records")]
    sources = ", ".join(f"{k} {v:,}" for k, v in result.posts.drop_duplicates("id")["source"].value_counts().items())
    return f"""<section id="{e.key}"><h2>{e.name}</h2>
<p class="muted">{made:%d %b %Y, %H:%M} local time. Posts in the last {config.SOCIAL_DAYS} days: {sources or 'none'}. News articles: {len(result.news)}.</p>
{coverage_note(result)}
<p class="verdict"><b>{head}</b> {detail}</p>
<div class="chart ranking" data-chart='{html.escape(json.dumps(ranking, ensure_ascii=False), quote=True)}'></div>
{summary_table(result)}
<h3>Price, levels and sentiment by asset</h3>
<div class="legend"><span><i class="line"></i>Hourly close</span><span><i class="dash"></i>Support and resistance</span>
<span><i class="dot"></i>Forecast for the next bar, with 80% range</span><span><i class="up"></i>Bullish day</span><span><i class="down"></i>Bearish day</span></div>
<div class="cards">{''.join(card(result, r) for r in result.summary.to_dict('records'))}</div>
<h3>Does the model work?</h3>{validation_table(result)}</section>"""


def checks():
    if not check.LOG.exists():
        return ""
    log = pd.read_csv(check.LOG, dtype={"actual_bar": str})
    s = check.summary(log)
    if s is None:
        return "<section><h2>Forecast check</h2><p>The forecasts above are saved. Run <code>python run.py check</code> after the next bar closes.</p></section>"
    rows = "".join(
        f"<tr><th scope='row'>{r['ticker']}</th><td>{pd.Timestamp(r['actual_bar']):%d %b %H:%M} UTC</td><td class='n'>{r['last_price']:,.2f}</td>"
        f"<td class='n'>{r['pred_price']:,.2f}</td><td class='n'>{r['actual']:,.2f}</td><td class='n'>{100 * (r['pred_price'] / r['actual'] - 1):+.2f}%</td>"
        f"<td>{'yes' if r['low'] <= r['actual'] <= r['high'] else 'no'}</td></tr>" for r in log.dropna(subset=["actual"]).to_dict("records"))
    return f"""<section><h2>Forecast check</h2><p>{s['checked']} forecasts checked: direction right {s['direction_right']} of {s['direction_total']},
inside the 80% range {s['inside_range']} of {s['checked']}, average error {s['mae_pct']:.2f}% (no-change forecast: {s['naive_mae_pct']:.2f}%). {s['waiting']} still waiting.</p>
<div class="scroll"><table><thead><tr><th>Asset</th><th>Bar</th><th class="n">Price before</th><th class="n">Forecast</th><th class="n">Actual</th>
<th class="n">Error</th><th>In range</th></tr></thead><tbody>{rows}</tbody></table></div></section>"""


def write_tables(results, folder):
    """The same numbers as CSV, and each post next to the first bar that could use it. No post text or author names."""
    table = pd.concat([r.summary.assign(exchange=r.exchange.key) for r in results]).drop(columns=["by_source", "why"])
    numbers = table.select_dtypes("number").columns
    table.assign(**table[numbers].round(4)).to_csv(folder / "summary.csv", index=False)
    frames = []
    for r in results:
        for ticker, p in r.posts.groupby("ticker"):
            starts = pd.DatetimeIndex(r.bars.loc[r.bars["ticker"] == ticker, "start"]).sort_values()
            i = starts.searchsorted(pd.DatetimeIndex(p["posted_at"] + features.DELAY), side="left")
            bar = [starts[k] if k < len(starts) else None for k in i]     # empty: that bar has not opened yet
            frames.append(p[["id", "source", "ticker", "posted_at", "views", "likes", "replies", "followers", "score"]].assign(first_bar_utc=bar))
    pd.concat(frames).sort_values("posted_at").round({"score": 3}).to_csv(folder / "posts_aligned.csv", index=False)


def write(results, path=None):
    path = path or config.REPORTS / "report.html"
    path.parent.mkdir(parents=True, exist_ok=True)
    write_tables(results, path.parent)
    template = (config.ROOT / "hengseng" / "report_template.html").read_text()
    direct = any(r.meta["source"] == "direct" for r in results)
    note = ("<p class='notice'>Test run without Apify: only public Telegram channels were read, and there is no LIHKG or Naver data.</p>" if direct else "")
    body = note + "".join(section(r) for r in results) + checks()
    path.write_text(template.replace("{{BODY}}", body))
    return path
