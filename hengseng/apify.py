"""Small Apify client: start an actor with a hard spending limit, wait, return the rows."""
import hashlib
import json
import time

import requests

from . import config

API = "https://api.apify.com/v2"
DONE = {"SUCCEEDED", "FAILED", "ABORTED", "TIMED-OUT"}


def run_actor(actor, run_input, budget_usd, refresh=False, wait_seconds=1500):
    """Rows of the actor's dataset. The same input is served from data/cache, so it is paid for once."""
    key = hashlib.sha256(json.dumps([actor, run_input], sort_keys=True).encode()).hexdigest()[:16]
    cache = config.CACHE / f"apify_{actor.split('/')[-1]}_{key}.json"
    if cache.exists() and not refresh:
        return json.loads(cache.read_text())["items"]
    if not config.APIFY_TOKEN:
        raise RuntimeError("APIFY_TOKEN is empty. Add it to .env, or run with --source direct.")

    session = requests.Session()
    session.headers["Authorization"] = f"Bearer {config.APIFY_TOKEN}"
    r = session.post(f"{API}/actors/{actor.replace('/', '~')}/runs", json=run_input,
                     params={"maxTotalChargeUsd": budget_usd}, timeout=60)
    if not r.ok:
        raise RuntimeError(f"{actor}: HTTP {r.status_code} {r.text[:300]}")
    run = r.json()["data"]
    deadline = time.time() + wait_seconds
    while run["status"] not in DONE:
        if time.time() > deadline:
            session.post(f"{API}/actor-runs/{run['id']}/abort", timeout=60)
            raise RuntimeError(f"{actor}: run {run['id']} took longer than {wait_seconds}s and was stopped")
        time.sleep(4)
        run = session.get(f"{API}/actor-runs/{run['id']}", timeout=60).json()["data"]

    items, offset = [], 0
    while True:
        page = session.get(f"{API}/datasets/{run['defaultDatasetId']}/items",
                           params={"clean": "true", "limit": 1000, "offset": offset}, timeout=120).json()
        items += page
        if len(page) < 1000:
            break
        offset += 1000
    # A run that hit its budget or failed half-way still has rows, so keep them and say so.
    if run["status"] != "SUCCEEDED":
        print(f"  warning: {actor} ended as {run['status']} with {len(items)} rows (run {run['id']})")
    if run["status"] != "SUCCEEDED" and not items:
        raise RuntimeError(f"{actor}: run {run['id']} ended as {run['status']} without rows")
    if not items:
        return items        # often a block or a hiccup at the site, so the next run may try again
    config.CACHE.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps({"actor": actor, "input": run_input, "run_id": run["id"], "status": run["status"],
                                 "usage_usd": run.get("usageTotalUsd"), "items": items}, ensure_ascii=False))
    return items
