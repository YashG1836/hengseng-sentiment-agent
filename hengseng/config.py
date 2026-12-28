"""Everything you may want to change: assets, sources, windows and spending limits."""
import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

APIFY_TOKEN = os.getenv("APIFY_TOKEN", "").strip()
EXA_API_KEY = os.getenv("EXA_API_KEY", "").strip()
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY", "").strip()

DATA = ROOT / "data"
CACHE = DATA / "cache"
REPORTS = ROOT / "reports"

SOCIAL_DAYS = 10      # window asked for in the brief
HISTORY_DAYS = 45     # longer Telegram-only window, used to validate the model


@dataclass(frozen=True)
class Asset:
    ticker: str          # Yahoo Finance symbol
    name: str
    aliases: tuple       # words that count as a mention
    codes: tuple = ()    # count only when written as a stock code
    not_about: str = ""  # regex for uses of the name that are not about the company as a stock


@dataclass(frozen=True)
class Exchange:
    key: str
    name: str
    tz: str
    currency: str
    index: str
    lang: str
    assets: tuple
    telegram: tuple


HK = Exchange(
    key="HK", name="Hong Kong (HKEX)", tz="Asia/Hong_Kong", currency="HK$", index="^HSI", lang="zh",
    assets=(
        Asset("0700.HK", "Tencent", ("騰訊", "腾讯", "企鵝"), ("0700", "00700", "700")),
        Asset("9988.HK", "Alibaba", ("阿里巴巴", "阿里", "BABA"), ("9988", "09988"), r"艾阿里|阿里(?:[·•]|山|地區|地区|健康|影業|影业)"),
        Asset("3690.HK", "Meituan", ("美團", "美团"), ("3690", "03690")),
        Asset("1810.HK", "Xiaomi", ("小米",), ("1810", "01810")),
        Asset("0981.HK", "SMIC", ("中芯",), ("0981", "00981", "981")),
    ),
    telegram=("jin10light", "FinanceNewsDaily", "golden_wind_news",
              "hongkongstocks", "aastocks_news"),
)

KR = Exchange(
    key="KR", name="Korea (KRX)", tz="Asia/Seoul", currency="₩", index="^KS11", lang="ko",
    assets=(
        Asset("005930.KS", "Samsung Electronics", ("삼성전자", "삼전"), ("005930",)),
        Asset("000660.KS", "SK hynix", ("하이닉스", "하닉"), ("000660",)),
        Asset("005380.KS", "Hyundai Motor", ("현대차", "현대자동차"), ("005380",), r"현대차\s*증권"),
        Asset("035420.KS", "NAVER", ("네이버", "NAVER"), ("035420",),
              # Naver is also where people read news and blogs
              r"(?:네이버|naver)\s*(?:뉴스|블로그|카페|증권|금융|프리미엄|포스트|밴드|검색|지도|폼|blog|cafe|news)"),
        Asset("373220.KS", "LG Energy Solution", ("LG에너지솔루션", "LG엔솔", "엘지엔솔"), ("373220",)),
    ),
    telegram=("FastStockNews", "davidstocknew", "YeouidoStory2", "bornlupin", "growthresearch",
              "easobi", "Yeouido_Lab", "corevalue", "stock_messenger", "awake_schedule",
              "darthacking", "siglab", "cahier_de_market", "tRADEhaven", "eugene2team",
              "hedgecat0301"),
)

EXCHANGES = {e.key: e for e in (HK, KR)}

# Apify actors. Prices are the free-plan prices shown in the Apify store in December 2026.
ACTORS = {
    "lihkg": "claude_code_reviewer/lihkg-scraper-en",
    "naver": "hgservices/naver-stock-discussion-scraper",
    "telegram": "fetch_cat/telegram-channel-posts-scraper",
}
# Hard spending limit per run in US$. Apify stops the run when the limit is reached.
# Together they stay below the US$5 of free monthly credit.
BUDGET_USD = {"lihkg_search": 0.45, "lihkg_threads": 1.20, "naver": 1.60, "telegram": 1.20}
TELEGRAM_PRICE_USD = {"start": 0.005, "post": 0.00045}
# The Telegram actor stops after 285 seconds, so busy channels need a run of their own.
TELEGRAM_CHANNELS_PER_RUN = {"HK": 1, "KR": 4}
LIHKG_THREADS_PER_KEYWORD = 20
LIHKG_REPLIES_PER_THREAD = 60
LIHKG_THREADS_TO_OPEN = 8
NAVER_POSTS_PER_STOCK = 120
