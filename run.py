"""Command line.

  python run.py plan                    what will be scraped, and the most it can cost
  python run.py report                  full run: scrape, score, validate, forecast, write reports/report.html
  python run.py report --source direct  same, without Apify (public Telegram pages only)
  python run.py check                   compare saved forecasts with what happened
"""
import argparse

from hengseng import check, config


def plan():
    for e in config.EXCHANGES.values():
        print(f"{e.name}: {', '.join(a.name for a in e.assets)}")
        print(f"  sources: {'LIHKG + Telegram' if e.key == 'HK' else 'Naver boards + Telegram'} ({len(e.telegram)} channels)")
    print("Apify actors:", ", ".join(config.ACTORS.values()))
    print(f"Spending limits (US$): {config.BUDGET_USD}, at most {sum(config.BUDGET_USD.values()):.2f} in total")
    print("Keys found:", ", ".join(k for k in ("APIFY_TOKEN", "EXA_API_KEY", "TAVILY_API_KEY") if getattr(config, k)) or "none")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=["plan", "report", "check"])
    p.add_argument("--source", choices=["apify", "direct"], default="apify")
    p.add_argument("--refresh", action="store_true", help="scrape again instead of using data/cache")
    p.add_argument("--placebo", type=int, default=60, help="number of shuffled-sentiment runs")
    args = p.parse_args()

    if args.command == "plan":
        plan()
    elif args.command == "check":
        log = check.resolve()
        print(log.to_string(index=False))
        print(check.summary(log) or "Nothing to check yet: the next bar has not closed.")
    else:
        from hengseng import pipeline, report
        results = [pipeline.run(e, args.source, args.refresh, args.placebo) for e in config.EXCHANGES.values()]
        for r in results:
            print(f"  {r.exchange.key}: {check.save(r)} new forecasts saved")
        print("Report:", report.write(results))


if __name__ == "__main__":
    main()
