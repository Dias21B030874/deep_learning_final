import json
import re
from collections import Counter
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

RAW_DIR = Path("data/raw")
TEST_PATH = Path("data/test/test_gold.jsonl")
OUT_PATH = RAW_DIR / "candidates_real.jsonl"

RE_DAMAGED = re.compile(
    r"брак|сломал|сломан|не\s+работа|не\s+включа|не\s+заряжа|разбит|трещин|порван|дыр[кч]|пятн|дефект|пот[её]к|протека|отвалил|"
    r"сынық|сынып|сынды|істемей|истемей|жасамай|бүлінген|заряд\s*(алмай|бермей)|езіліп|жыртық|жыртыл|ақау", re.IGNORECASE
)
RE_WRONG = re.compile(
    r"не\s+тот|не\s+та\b|не\s+то\b|другой\s+(цвет|размер|товар)|другую\s+модель|вместо\s|перепутал|не\s+соответствует|"
    r"басқа\s*(товар|зат|модель|түс|размер)|орнына|ауысып|қате\s+сал|басқасын", re.IGNORECASE
)
RE_LATE = re.compile(
    r"задерж|опозда|долго\s+(ш[её]л|шла|шло|шли|вез|едет|ид[её]т|ждат|доставля)|"
    r"не\s+(приш[её]л|пришла|пришло|пришли|дош[её]л|дошла|доставил|прив[её]з)|потерял|утеря|перенос|"
    r"кешік|кешіг|келмеді|келмей|жетпеді|жетпей|жоғал|ұзақ\s+(күт|кел|жет)", re.IGNORECASE
)
KK_CHARS = re.compile(r"[әғқңөұүһі]", re.IGNORECASE)
KK_WORDS = re.compile(r"\b(жоқ|емес|өте|нашар|жақсы|зат|келді|болды|алдым|берді|үшін|керек|бар|деп|мен|сіз)\b", re.IGNORECASE)
RU_WORDS = re.compile(r"\b(очень|товар|приш[её]л|пришла|заказ|деньги|возврат|просто|вообще|работает|качество|нет|но|или|для)\b", re.IGNORECASE)

def read_csv_auto(path: Path) -> pd.DataFrame:
    first_line = path.open("r", encoding="utf-8", errors="ignore").readline()
    sep = "\t" if "\t" in first_line else (";" if first_line.count(";") > first_line.count(",") else ",")
    return pd.read_csv(path, sep=sep, on_bad_lines="skip", low_memory=False)

def pick_text_col(df: pd.DataFrame) -> str:
    for c in df.columns:
        if c.lower().strip() in {"text", "review", "comment", "content", "sentence", "review_text", "text_cleaned"}:
            return c
    str_cols = [c for c in df.columns if df[c].dtype == "object"]
    return max(str_cols, key=lambda c: df[c].dropna().astype(str).str.len().mean())

def filter_negative(df: pd.DataFrame) -> pd.DataFrame:
    cols = {c.lower().strip(): c for c in df.columns}
    for name in ("score", "rating", "stars", "mark"):
        if name in cols:
            vals = pd.to_numeric(df[cols[name]], errors="coerce")
            return df[vals <= 2]
    for name in ("sentiment", "label", "polarity", "class"):
        if name in cols:
            s = df[cols[name]].astype(str).str.lower().str.strip()
            if s.str.contains("neg").any():
                return df[s.str.contains("neg")]
            vals = pd.to_numeric(s, errors="coerce")
            if vals.max() <= 2:
                return df[vals == vals.min()]
            return df[vals <= 2]
    return df

def guess_lang(t: str) -> str:
    has_kk = bool(KK_CHARS.search(t) or KK_WORDS.search(t))
    has_ru = bool(RU_WORDS.search(t))
    if has_kk and has_ru:
        return "mixed"
    return "kk" if has_kk else "ru"

def guess_problem(t: str):
    if RE_DAMAGED.search(t): return "damaged"
    if RE_WRONG.search(t): return "wrong_item"
    if RE_LATE.search(t): return "late_delivery"
    return None

test_rows = [json.loads(l) for l in TEST_PATH.open(encoding="utf-8")]
test_texts = [r["text"].strip().lower() for r in test_rows]
test_set = set(test_texts)

seen, cands = set(), []
for path in sorted(RAW_DIR.rglob("*.csv")):
    df = read_csv_auto(path)
    tcol = pick_text_col(df)
    neg = filter_negative(df)
    ds = "rureviews" if ("rureview" in path.name.lower() or "clothing" in path.name.lower()) else "kazsandra"
    print(f"{path.name:40s} | всего={len(df):6d} | негатив={len(neg):6d} | col={tcol}")
    for raw in neg[tcol].dropna().astype(str):
        text = re.sub(r"\s+", " ", raw).strip()
        if not (20 <= len(text) <= 1500):
            continue
        low = text.lower()
        if low in seen or low in test_set:
            continue
        prob = guess_problem(text)
        if not prob:
            continue
        seen.add(low)
        cands.append({
            "dataset": ds,
            "source_file": path.name,
            "text": text,
            "auto_problem": prob,
            "auto_lang": guess_lang(text),
        })

print(f"\nНайдено уникальных кандидатов до TF-IDF leakage check: {len(cands)}")
if cands:
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5))
    vec.fit(test_texts + [c["text"].lower() for c in cands])
    sims = cosine_similarity(vec.transform([c["text"].lower() for c in cands]), vec.transform(test_texts)).max(axis=1)
    kept, dropped, flagged = [], 0, 0
    for c, s in zip(cands, sims):
        c["max_test_sim"] = round(float(s), 3)
        if s >= 0.90:
            dropped += 1
            continue
        if s >= 0.80:
            flagged += 1
        kept.append(c)
    with OUT_PATH.open("w", encoding="utf-8") as f:
        for c in kept:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    print(f"Leakage check vs test: dropped (>=0.90)={dropped}, flagged (0.80-0.90)={flagged}, осталось={len(kept)}")
    print("По (dataset, problem, lang):")
    for k, v in sorted(Counter((c["dataset"], c["auto_problem"], c["auto_lang"]) for c in kept).items()):
        print(f"  {k}: {v}")
