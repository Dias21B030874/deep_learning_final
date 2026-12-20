import csv
import json
import re
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

SRC = Path("data/test/testSet_v1.json")
RAW_CSV = Path("data/raw_test_unlabeled.csv")
GOLD_TMP = Path("data/test/test_gold_template.jsonl")

CLASS_MAP = {"Damaged": "damaged", "Wrong_Item": "wrong_item", "Late_Delivery": "late_delivery"}
LANG_MAP = {"Kazakh": "kk", "Russian": "ru", "Mixed": "mixed"}

def get_source(prob, lang, idx):
    if (prob, lang) == ("damaged", "kk"): return "2gis" if idx == 12 else "kaspi"
    if (prob, lang) == ("damaged", "ru"):
        if idx <= 25 or 38 <= idx <= 44 or idx in (48, 49): return "kaspi"
        return "wildberries" if (26 <= idx <= 37 or 45 <= idx <= 47) else "2gis"
    if (prob, lang) in {("damaged", "mixed"), ("wrong_item", "kk"), ("wrong_item", "mixed")}: return "kaspi"
    if (prob, lang) == ("wrong_item", "ru"):
        return "kaspi" if (idx <= 7 or idx == 16) else ("wildberries" if idx <= 15 else "2gis")
    if (prob, lang) == ("late_delivery", "kk"): return "kaspi" if idx == 1 else "2gis"
    if (prob, lang) == ("late_delivery", "ru"):
        return "kaspi" if idx <= 2 else ("wildberries" if idx <= 4 else "2gis")
    return "2gis"

PII_RE = re.compile(r"((\+?7|8)[\s\-\(]*\d{3}[\s\-\)]*\d{3}[\s\-]*\d{2}[\s\-]*\d{2}|[\w.\-]+@[\w.\-]+\.\w+|\b\d{8,}\b)")

raw = json.loads(SRC.read_text(encoding="utf-8"))
rows = []
for pk, langs in raw.items():
    prob = CLASS_MAP[pk]
    for lk, items in langs.items():
        lang = LANG_MAP[lk]
        for k, text in sorted(items.items(), key=lambda x: int(x[0])):
            idx = int(k)
            rows.append({
                "id": f"{prob}_{lang}_{idx:02d}",
                "source_platform": get_source(prob, lang, idx),
                "problem_type": prob,
                "language": lang,
                "raw_text": text.strip(),
            })

texts = [r["raw_text"].lower() for r in rows]
pii = [r["id"] for r in rows if PII_RE.search(r["raw_text"])]

vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5))
sim = cosine_similarity(vec.fit_transform(texts))
dups = sorted(
    [(round(float(sim[i, j]), 3), rows[i]["id"], rows[j]["id"])
     for i in range(len(rows)) for j in range(i + 1, len(rows)) if sim[i, j] >= 0.70],
    reverse=True,
)
lens = sorted(len(r["raw_text"]) for r in rows)

RAW_CSV.parent.mkdir(parents=True, exist_ok=True)
with RAW_CSV.open("w", newline="", encoding="utf-8-sig") as f:
    w = csv.DictWriter(f, fieldnames=["id", "source_platform", "raw_text"])
    w.writeheader()
    for r in rows: w.writerow({k: r[k] for k in ["id", "source_platform", "raw_text"]})

with GOLD_TMP.open("w", encoding="utf-8") as f:
    for r in rows:
        f.write(json.dumps({
            "id": r["id"], "source_platform": r["source_platform"], "is_synthetic": False,
            "text": r["raw_text"],
            "label": {"product": "", "problem_type": r["problem_type"], "customer_request": "", "language": r["language"]},
        }, ensure_ascii=False) + "\n")

print(f"Всего: {len(rows)} | PII: {pii}")
print(f"Длины (симв.): median={lens[len(lens)//2]}, p95={lens[int(len(lens)*0.95)]}, max={lens[-1]}")
print("Похожие пары (>=0.70):", dups[:15])
