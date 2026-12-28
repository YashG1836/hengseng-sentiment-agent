"""Score posts from -1 (bearish) to +1 (bullish).

Two parts are combined:
1. a finance BERT for the language (Korean or Chinese): P(positive) - P(negative);
2. a short list of trading slang, because the BERT models learned from news and miss forum language.
"""
import hashlib
import json
import re

import numpy as np

from . import config

MODELS = {"ko": "snunlp/KR-FinBert-SC", "zh": "yiyanghkust/finbert-tone-chinese"}

SLANG = {
    "ko": {
        +1: ["가즈아", "떡상", "상한가", "풀매수", "불기둥", "신고가", "급등", "폭등", "저점매수", "추매", "간다", "순매수"],
        -1: ["떡락", "하한가", "손절", "물렸", "폭락", "급락", "개잡주", "한강", "설거지", "공매도", "망했", "흑우", "순매도"],
    },
    "zh": {  # written in simplified form; posts are converted before matching
        +1: ["捞底", "抄底", "爆升", "起飞", "破顶", "加仓", "追入", "大升", "买入评级", "上望", "利好", "净流入", "净买入"],
        -1: ["插水", "炒燶", "蟹货", "沽货", "止蚀", "大跌", "暴跌", "接火棒", "走佬", "韭菜", "爆煲", "利淡", "净流出", "净卖出"],
    },
}

_loaded = {}


def simplify(text):
    from opencc import OpenCC
    if "cc" not in _loaded:
        _loaded["cc"] = OpenCC("t2s")
    return _loaded["cc"].convert(text)


def clean(text, lang):
    text = re.sub(r"https?://\S+|t\.me/\S+", " ", text)
    text = re.sub(r"[^\S\n]+", " ", text).strip()
    return simplify(text) if lang == "zh" else text


def slang_score(text, lang):
    up = sum(w in text for w in SLANG[lang][+1])
    down = sum(w in text for w in SLANG[lang][-1])
    return (up - down) / (up + down) if up + down else 0.0


def around_mention(text, words, size=220):
    """The part of a long post around the first mention of this stock."""
    if len(text) <= size:
        return text
    spots = [i for w in words if (i := text.lower().find(w.lower())) >= 0]
    start = max(0, min(spots, default=0) - size // 3)
    return text[start:start + size]


def about(text, words, size=220):
    """The lines and sentences that name this stock. Market round-ups cover many stocks, and one can rise while another falls."""
    parts = [p.strip() for p in re.split(r"[\n;；。!！?？]|(?<=다)\. |(?=[📈📉✅📌🔹🔽🔵📍])", text) if p.strip()]
    named = [p for p in parts if any(w.lower() in p.lower() for w in words)]
    if not named:
        return text[:size]          # a stock board or a thread about the stock: the post need not repeat the name
    return around_mention(" ".join(dict.fromkeys(named)), words, size)


def model_scores(texts, lang, batch=32):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    if lang not in _loaded:
        name = MODELS[lang]
        device = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
        model = AutoModelForSequenceClassification.from_pretrained(name).to(device).eval()
        labels = {v.lower(): int(k) for k, v in model.config.id2label.items()}
        _loaded[lang] = (AutoTokenizer.from_pretrained(name), model, device, labels["positive"], labels["negative"])
    tokenizer, model, device, pos, neg = _loaded[lang]
    out = np.zeros(len(texts))
    order = np.argsort([len(t) for t in texts])     # similar lengths together: less padding
    for i in range(0, len(order), batch):
        idx = order[i:i + batch]
        enc = tokenizer([texts[j] for j in idx], truncation=True, max_length=256, padding=True, return_tensors="pt").to(device)
        with torch.no_grad():
            p = model(**enc).logits.softmax(-1).float().cpu().numpy()
        out[idx] = p[:, pos] - p[:, neg]
    return out


def score(texts, lang, words=None):
    """`words` is one list of company names per text, used to cut long posts."""
    prepared = [clean(t, lang) for t in texts]
    if words is not None:
        prepared = [about(t, [clean(w, lang) for w in ws]) for t, ws in zip(prepared, words)]
    cache = config.CACHE / f"scores_{lang}.json"
    known = json.loads(cache.read_text()) if cache.exists() else {}
    keys = [hashlib.sha1(t.encode()).hexdigest()[:20] for t in prepared]
    new = {k: t for k, t in zip(keys, prepared) if k not in known}
    if new:
        known.update(zip(new, map(float, model_scores(list(new.values()), lang))))
        config.CACHE.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps(known))
    bert = np.array([known[k] for k in keys])
    slang = np.array([slang_score(t, lang) for t in prepared])
    return np.where(slang != 0, 0.5 * bert + 0.5 * slang, bert)
