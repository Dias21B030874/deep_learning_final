import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.prompting import (
    build_messages,
    generate_one,
    parse_prediction,
    sample_fewshot,
    score_one,
)

MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"


def get_device_dtype():
    if torch.backends.mps.is_available():
        return "mps", torch.bfloat16
    if torch.cuda.is_available():
        dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
        return "cuda", dtype
    return "cpu", torch.float32


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["val", "test"], default="val")
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--max_new_tokens", type=int, default=160)
    ap.add_argument("--limit", type=int, default=0, help=">0 для быстрого smoke-теста на N строках val")
    args = ap.parse_args()

    with Path("data/train/train.jsonl").open(encoding="utf-8") as f:
        train_rows = [json.loads(line) for line in f]
    eval_path = Path("data/val/val_gold.jsonl" if args.split == "val" else "data/test/test_gold.jsonl")
    with eval_path.open(encoding="utf-8") as f:
        eval_rows = [json.loads(line) for line in f]
    if args.limit > 0:
        eval_rows = eval_rows[:args.limit]

    device, dtype = get_device_dtype()
    print(f"Device: {device} | dtype: {dtype} | split: {args.split} ({len(eval_rows)} rows) | k={args.k}")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=dtype).to(device)
    model.eval()
    model.generation_config.temperature = None
    model.generation_config.top_p = None
    model.generation_config.top_k = None

    out_dir = Path("predictions")
    out_dir.mkdir(exist_ok=True)

    metric_keys = [
        "field_accuracy", "valid_json", "exact_match",
        "acc_product", "acc_problem_type", "acc_customer_request", "acc_language",
    ]
    summary = []

    for seed in args.seeds:
        shots = sample_fewshot(train_rows, seed=seed, k=args.k)
        suffix = f"_limit{args.limit}" if args.limit > 0 else ""
        out_path = out_dir / f"fewshot_{args.split}_seed{seed}{suffix}.jsonl"
        scores, invalid_cnt = [], 0
        t0 = time.time()

        with out_path.open("w", encoding="utf-8") as f:
            for idx, row in enumerate(tqdm(eval_rows, desc=f"fewshot {args.split} seed={seed}")):
                msgs = build_messages(row["text"], shots=shots, gold_label=None)
                raw = generate_one(
                    model, tokenizer, msgs, device=device, max_new_tokens=args.max_new_tokens
                )
                pred = parse_prediction(raw)
                sc = score_one(pred, row["label"])
                scores.append(sc)
                if sc["invalid_values"]:
                    invalid_cnt += 1
                if args.limit > 0 and idx < 5:
                    print(f"\n[{row['id']}] RAW: {raw}\n          GOLD: {row['label']} | SCORE: {sc['field_accuracy']:.2f}")
                f.write(json.dumps({
                    "id": row["id"],
                    "raw_output": raw,
                    "gold": row["label"],
                    "pred": pred,
                    "score": sc,
                }, ensure_ascii=False) + "\n")

        elapsed = time.time() - t0
        agg = {k: float(np.mean([s[k] for s in scores])) for k in metric_keys}
        agg["invalid_value_rows"] = invalid_cnt
        summary.append(agg)
        print(
            f"seed={seed} | field_acc={agg['field_accuracy']:.3f} | valid_json={agg['valid_json']:.3f} | "
            f"exact={agg['exact_match']:.3f} | prod={agg['acc_product']:.3f} | prob={agg['acc_problem_type']:.3f} | "
            f"req={agg['acc_customer_request']:.3f} | lang={agg['acc_language']:.3f} | "
            f"out_of_set={invalid_cnt} | {elapsed:.1f}s"
        )

    print("\n=== FEW-SHOT MEAN ± STD ===")
    for k in metric_keys:
        vals = [s[k] for s in summary]
        print(f"  {k:22s}: {np.mean(vals):.3f} ± {np.std(vals, ddof=1) if len(vals) > 1 else 0:.3f}")


if __name__ == "__main__":
    main()
