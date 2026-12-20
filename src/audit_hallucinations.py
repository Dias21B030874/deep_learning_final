import csv
import json
from pathlib import Path

PRED_DIR = Path("predictions")
OUT_CSV = Path("results/hallucination_audit.csv")
OUT_SUMMARY_CSV = Path("results/hallucination_summary.csv")
MANUAL_TEMPLATE_CSV = Path("results/hallucination_manual.csv")

SETUPS = {
    "fewshot": "fewshot_test_seed{seed}.jsonl",
    "lora_r32": "lora_r32_test_seed{seed}.jsonl",
    "qlora_r32": "qlora_r32_test_seed{seed}.jsonl",
}
SEEDS = [42, 43, 44]

REQUEST_ACTIONS = {
    "refund",
    "replacement",
    "compensation",
    "delivery_update",
}


def audit_row(rec: dict) -> dict:
    gold = rec.get("gold") or {}
    pred = rec.get("pred")
    score = rec.get("score") or {}

    invalid_json = int(not isinstance(pred, dict) or score.get("valid_json", 1) == 0)
    out_of_set = int(bool(score.get("invalid_values")))
    format_error = int(bool(invalid_json or out_of_set))

    unsupported_req = 0
    fabricated_prod = 0
    lang_mismatch = 0

    if isinstance(pred, dict):
        if gold.get("customer_request") == "complaint_only" and pred.get("customer_request") in REQUEST_ACTIONS:
            unsupported_req = 1

        # "other" intentionally NOT excluded: if gold is unknown, predicting "other"
        # claims a non-empty product category outside the closed known set.
        if gold.get("product") == "unknown" and pred.get("product") not in (None, "", "unknown"):
            fabricated_prod = 1

        if gold.get("language") and pred.get("language") != gold.get("language"):
            lang_mismatch = 1

    json_hallucination = int(bool(unsupported_req or fabricated_prod))
    return {
        "invalid_json": invalid_json,
        "out_of_set": out_of_set,
        "format_error": format_error,
        "unsupported_req": unsupported_req,
        "fabricated_prod": fabricated_prod,
        "json_hallucination": json_hallucination,
        "lang_mismatch": lang_mismatch,
    }


def main() -> None:
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    rows_out = []

    for setup, pattern in SETUPS.items():
        for seed in SEEDS:
            path = PRED_DIR / pattern.format(seed=seed)
            if not path.exists():
                continue
            recs = [json.loads(line) for line in path.open(encoding="utf-8")]
            audited = [audit_row(r) for r in recs]
            n = len(audited) or 1
            rows_out.append({
                "setup": setup,
                "seed": seed,
                "n": len(audited),
                "json_hallucination_rate": round(sum(x["json_hallucination"] for x in audited) / n, 4),
                "format_error_rate": round(sum(x["format_error"] for x in audited) / n, 4),
                "lang_mismatch_rate": round(sum(x["lang_mismatch"] for x in audited) / n, 4),
                "invalid_json_cnt": sum(x["invalid_json"] for x in audited),
                "out_of_set_cnt": sum(x["out_of_set"] for x in audited),
                "unsupported_req_cnt": sum(x["unsupported_req"] for x in audited),
                "fabricated_prod_cnt": sum(x["fabricated_prod"] for x in audited),
            })

    fieldnames = [
        "setup",
        "seed",
        "n",
        "json_hallucination_rate",
        "format_error_rate",
        "lang_mismatch_rate",
        "invalid_json_cnt",
        "out_of_set_cnt",
        "unsupported_req_cnt",
        "fabricated_prod_cnt",
    ]
    with OUT_CSV.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows_out)

    # Mean ± std summary per setup (for the main report table)
    summary_rows = []
    for setup in SETUPS:
        sub = [r for r in rows_out if r["setup"] == setup]
        if not sub:
            continue
        def fmt(col: str) -> str:
            vals = [r[col] for r in sub]
            mean = sum(vals) / len(vals)
            var = sum((v - mean) ** 2 for v in vals) / (len(vals) - 1) if len(vals) > 1 else 0.0
            return f"{mean:.3f} ± {var ** 0.5:.3f}"
        summary_rows.append({
            "setup": setup,
            "seeds": len(sub),
            "json_hallucination_rate": fmt("json_hallucination_rate"),
            "format_error_rate": fmt("format_error_rate"),
            "lang_mismatch_rate": fmt("lang_mismatch_rate"),
        })

    with OUT_SUMMARY_CSV.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["setup", "seeds", "json_hallucination_rate", "format_error_rate", "lang_mismatch_rate"],
        )
        writer.writeheader()
        writer.writerows(summary_rows)

    # Prepare 30-row manual audit template from LoRA r=32 seed 42 error cases / sample
    lora_path = PRED_DIR / "lora_r32_test_seed42.jsonl"
    if lora_path.exists() and not MANUAL_TEMPLATE_CSV.exists():
        recs = [json.loads(line) for line in lora_path.open(encoding="utf-8")]
        errors = [r for r in recs if (r.get("score") or {}).get("exact_match", 1) == 0]
        picked = (errors + recs)[:30]
        with MANUAL_TEMPLATE_CSV.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=["id", "gold_product", "pred_product", "gold_req", "pred_req", "criterion", "is_hal", "comment"],
            )
            writer.writeheader()
            for r in picked:
                g = r.get("gold") or {}
                p = r.get("pred") or {}
                writer.writerow({
                    "id": r.get("id", ""),
                    "gold_product": g.get("product", ""),
                    "pred_product": p.get("product", ""),
                    "gold_req": g.get("customer_request", ""),
                    "pred_req": p.get("customer_request", ""),
                    "criterion": "",
                    "is_hal": "",
                    "comment": "",
                })

    print(f"Wrote {len(rows_out)} rows to {OUT_CSV}")


if __name__ == "__main__":
    main()
