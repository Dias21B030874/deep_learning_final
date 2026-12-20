import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

METRICS = [
    "field_accuracy",
    "valid_json",
    "exact_match",
    "acc_product",
    "acc_problem_type",
    "acc_customer_request",
    "acc_language",
]
FIELDS = ["product", "problem_type", "customer_request", "language"]
SEEDS = [42, 43, 44]


def load_jsonl(path: Path):
    return [json.loads(line) for line in path.open(encoding="utf-8")]


def load_gold_texts(split: str) -> dict:
    path = Path("data") / split / f"{split}_gold.jsonl"
    if not path.exists():
        return {}
    return {row["id"]: row.get("text", "") for row in load_jsonl(path)}


def get_gold(row: dict) -> dict:
    return row.get("gold") or row.get("label") or {}


def get_score(row: dict) -> dict:
    return row.get("score") or row.get("scores") or {}


def summarize_pred_file(path: Path) -> dict:
    rows = load_jsonl(path)
    agg = {m: float(np.mean([get_score(r)[m] for r in rows])) for m in METRICS}
    agg["n"] = len(rows)
    agg["out_of_set"] = sum(bool(get_score(r).get("invalid_values")) for r in rows)
    return agg


def mean_std_str(vals: list[float], digits: int = 3) -> str:
    arr = np.array(vals, dtype=float)
    if len(arr) == 1:
        return f"{arr[0]:.{digits}f}"
    return f"{arr.mean():.{digits}f} ± {arr.std(ddof=1):.{digits}f}"


def paired_bootstrap_ci(
    scores_a: np.ndarray,
    scores_b: np.ndarray,
    n_boot: int = 10000,
    seed: int = 42,
) -> tuple[float, float, float, float]:
    """Paired bootstrap over item-level scores (A - B)."""
    assert len(scores_a) == len(scores_b)
    rng = np.random.default_rng(seed)
    diff = scores_a - scores_b
    n = len(diff)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = diff[idx].mean(axis=1)
    mean_diff = float(diff.mean())
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    # Two-sided bootstrap p-value
    p_val = float(2 * min(np.mean(boot_means <= 0), np.mean(boot_means >= 0)))
    return mean_diff, float(lo), float(hi), min(p_val, 1.0)


def load_item_matrix(prefix: str, split: str, metric: str) -> tuple[list, np.ndarray]:
    """Returns (ids, array[n_seeds, n_items]) aligned by item id."""
    per_seed = []
    ref_ids = None
    for s in SEEDS:
        path = Path("predictions") / f"{prefix}_seed{s}_{split}.jsonl"
        if not path.exists():
            path = Path("predictions") / f"{prefix}_{split}_seed{s}.jsonl"
        rows = sorted(load_jsonl(path), key=lambda r: r["id"])
        ids = [r["id"] for r in rows]
        if ref_ids is None:
            ref_ids = ids
        else:
            assert ids == ref_ids, f"ID mismatch in {path}"
        per_seed.append([get_score(r)[metric] for r in rows])
    return ref_ids, np.array(per_seed, dtype=float)


def pred_path(method_key: str, seed: int, split: str) -> Path:
    if method_key == "fewshot":
        return Path("predictions") / f"fewshot_{split}_seed{seed}.jsonl"
    return Path("predictions") / f"{method_key}_seed{seed}_{split}.jsonl"


def main():
    Path("results").mkdir(exist_ok=True)
    Path("experiments").mkdir(exist_ok=True)

    run_metas = {}
    for p in sorted(Path("runs").glob("*.json")):
        meta = json.loads(p.read_text(encoding="utf-8"))
        run_metas[meta["tag"]] = meta

    # 1. Flat experiment_log.csv
    exp_rows = []
    configs = [
        ("fewshot", "Few-Shot (k=5)", 0, SEEDS, ["val", "test"]),
        ("lora_r8", "LoRA (r=8)", 8, [42], ["val"]),
        ("lora_r32", "LoRA (r=32)", 32, SEEDS, ["val", "test"]),
        ("qlora_r32", "QLoRA 4-bit (r=32)", 32, SEEDS, ["val", "test"]),
    ]

    for key, label, rank, seeds, splits in configs:
        for sp in splits:
            for s in seeds:
                pp = pred_path(key, s, sp)
                if not pp.exists():
                    continue
                agg = summarize_pred_file(pp)
                tag = f"{key}_seed{s}"
                meta = run_metas.get(tag, {})
                eval_meta = meta.get("eval", {}).get(sp, {})
                exp_rows.append({
                    "method": key,
                    "label": label,
                    "r": rank,
                    "seed": s,
                    "split": sp,
                    "n": agg["n"],
                    **{m: round(agg[m], 4) for m in METRICS},
                    "out_of_set": agg["out_of_set"],
                    "train_loss": meta.get("train_loss", ""),
                    "train_time_sec": meta.get("train_time_sec", ""),
                    "peak_vram_gb": meta.get("peak_vram_gb", ""),
                    "latency_ms": eval_meta.get("latency_ms", ""),
                })

    csv_path = Path("experiments/experiment_log.csv")
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(exp_rows[0].keys()))
        writer.writeheader()
        writer.writerows(exp_rows)

    # 2. Markdown summary tables (val + test)
    md = ["# Evaluation Summary\n"]

    for sp in ["val", "test"]:
        md.append(f"## {sp.upper()} Split (mean ± std across seeds)\n")
        md.append(
            "| Method | Seeds | Field Acc | Exact Match | Valid JSON | Product | Problem | Request | Lang | Out-of-set | Train (s) | VRAM (GB) | Latency (ms) |"
        )
        md.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        for key, label, _, seeds, splits in configs:
            if sp not in splits:
                continue
            subset = [r for r in exp_rows if r["method"] == key and r["split"] == sp]
            if not subset:
                continue
            tr_times = [r["train_time_sec"] for r in subset if r["train_time_sec"] != ""]
            vrams = [r["peak_vram_gb"] for r in subset if r["peak_vram_gb"] != ""]
            lats = [r["latency_ms"] for r in subset if r["latency_ms"] != ""]
            md.append(
                f"| {label} | {len(subset)} | "
                f"{mean_std_str([r['field_accuracy'] for r in subset])} | "
                f"{mean_std_str([r['exact_match'] for r in subset])} | "
                f"{mean_std_str([r['valid_json'] for r in subset])} | "
                f"{mean_std_str([r['acc_product'] for r in subset])} | "
                f"{mean_std_str([r['acc_problem_type'] for r in subset])} | "
                f"{mean_std_str([r['acc_customer_request'] for r in subset])} | "
                f"{mean_std_str([r['acc_language'] for r in subset])} | "
                f"{mean_std_str([r['out_of_set'] for r in subset], 1)} | "
                f"{mean_std_str(tr_times, 1) if tr_times else '—'} | "
                f"{mean_std_str(vrams, 2) if vrams else '—'} | "
                f"{mean_std_str(lats, 1) if lats else '—'} |"
            )
        md.append("")

    # 3. Paired Bootstrap 95% CI on TEST (item-level, averaged across 3 seeds)
    md.append("## Paired Bootstrap 95% CI on TEST (10,000 resamples, seed-averaged per item)\n")
    md.append("| Comparison | Metric | Δ Mean | 95% CI | p-value |")
    md.append("| :--- | :--- | :---: | :---: | :---: |")

    comparisons = [
        ("lora_r32", "fewshot", "LoRA r=32 vs Few-Shot"),
        ("qlora_r32", "fewshot", "QLoRA r=32 vs Few-Shot"),
        ("lora_r32", "qlora_r32", "LoRA r=32 vs QLoRA r=32"),
    ]
    for m_a, m_b, title in comparisons:
        for metric in ["field_accuracy", "exact_match"]:
            _, mat_a = load_item_matrix(m_a, "test", metric)
            _, mat_b = load_item_matrix(m_b, "test", metric)
            diff, lo, hi, p = paired_bootstrap_ci(mat_a.mean(axis=0), mat_b.mean(axis=0))
            md.append(f"| {title} | `{metric}` | {diff:+.4f} | [{lo:+.4f}, {hi:+.4f}] | {p:.4f} |")
    md.append("")

    # 4. Language slices on TEST
    md.append("## TEST Breakdown by Language Slice (field_accuracy, mean ± std over 3 seeds)\n")
    sample_test = load_jsonl(pred_path("lora_r32", 42, "test"))
    langs = sorted({get_gold(r).get("language", "unknown") for r in sample_test})
    lang_counts = Counter(get_gold(r).get("language", "unknown") for r in sample_test)

    header = "| Method | " + " | ".join(f"`{lg}` (n={lang_counts[lg]})" for lg in langs) + " |"
    sep = "| :--- | " + " | ".join(":---:" for _ in langs) + " |"
    md.extend([header, sep])

    for key, label in [("fewshot", "Few-Shot (k=5)"), ("lora_r32", "LoRA (r=32)"), ("qlora_r32", "QLoRA 4-bit (r=32)")]:
        slice_vals = defaultdict(list)
        for s in SEEDS:
            rows = load_jsonl(pred_path(key, s, "test"))
            for lg in langs:
                lg_rows = [r for r in rows if get_gold(r).get("language") == lg]
                slice_vals[lg].append(float(np.mean([get_score(r)["field_accuracy"] for r in lg_rows])))
        md.append(f"| {label} | " + " | ".join(mean_std_str(slice_vals[lg]) for lg in langs) + " |")
    md.append("")

    # 5. Error audit for LoRA r=32 (seed 42 — saved adapter) + top confusions
    texts = load_gold_texts("test")
    best_rows = load_jsonl(pred_path("lora_r32", 42, "test"))
    audit = []
    confusions = defaultdict(Counter)

    for r in best_rows:
        gold = get_gold(r)
        pred = r.get("pred") or {}
        sc = get_score(r)
        wrong = []
        for fld in FIELDS:
            if pred.get(fld) != gold.get(fld):
                wrong.append(fld)
                confusions[fld][(str(gold.get(fld)), str(pred.get(fld)))] += 1
        if wrong or sc.get("invalid_values"):
            audit.append({
                "id": r["id"],
                "text": texts.get(r["id"], ""),
                "n_wrong": len(wrong),
                "wrong_fields": wrong,
                "invalid_values": sc.get("invalid_values", []),
                "gold": gold,
                "pred": pred,
                "raw_output": r.get("raw_output", ""),
            })

    audit.sort(key=lambda x: (-x["n_wrong"], x["id"]))
    audit_path = Path("results/error_audit.jsonl")
    with audit_path.open("w", encoding="utf-8") as f:
        for item in audit:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    md.append(f"## Top Confusions on TEST (`lora_r32_seed42`, {len(audit)}/{len(best_rows)} rows with ≥1 error)\n")
    for fld in FIELDS:
        top = confusions[fld].most_common(5)
        if not top:
            continue
        pairs = ", ".join(f"`{g}` → `{p}` ({c})" for (g, p), c in top)
        md.append(f"- **{fld}:** {pairs}")
    md.append("")

    report = "\n".join(md)
    Path("results/summary_table.md").write_text(report, encoding="utf-8")
    print(report)
    print(f"Saved: {csv_path}, results/summary_table.md, {audit_path}")


if __name__ == "__main__":
    main()
