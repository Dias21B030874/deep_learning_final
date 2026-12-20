import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import torch
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from torch.utils.data import Dataset
from tqdm import tqdm
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    Trainer,
    TrainingArguments,
    set_seed,
)

from src.prompting import (
    build_messages,
    generate_one,
    label_to_json,
    parse_prediction,
    score_one,
)

MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
METRICS = [
    "field_accuracy", "valid_json", "exact_match",
    "acc_product", "acc_problem_type", "acc_customer_request", "acc_language",
]


def load_jsonl(path):
    return [json.loads(line) for line in Path(path).open(encoding="utf-8")]


class SFTDataset(Dataset):
    def __init__(self, rows, tokenizer, max_seq_len=1024):
        self.samples = []
        eos = tokenizer.eos_token or ""
        for row in rows:
            prompt = tokenizer.apply_chat_template(
                build_messages(row["text"]), tokenize=False, add_generation_prompt=True
            )
            p_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
            t_ids = tokenizer(label_to_json(row["label"]) + eos, add_special_tokens=False)["input_ids"]
            p_ids = p_ids[: max_seq_len - len(t_ids)]
            ids = p_ids + t_ids
            self.samples.append({
                "input_ids": ids,
                "attention_mask": [1] * len(ids),
                "labels": [-100] * len(p_ids) + t_ids,
            })

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        return self.samples[i]


def make_collator(pad_id):
    def collate(batch):
        max_len = max(len(x["input_ids"]) for x in batch)
        pad = lambda seq, v: seq + [v] * (max_len - len(seq))
        return {
            "input_ids": torch.tensor([pad(x["input_ids"], pad_id) for x in batch]),
            "attention_mask": torch.tensor([pad(x["attention_mask"], 0) for x in batch]),
            "labels": torch.tensor([pad(x["labels"], -100) for x in batch]),
        }
    return collate


def evaluate(model, tokenizer, rows, split, tag, max_new_tokens=160):
    model.eval()
    model.gradient_checkpointing_disable()
    model.config.use_cache = True
    model.generation_config.do_sample = False

    out_path = Path("predictions") / f"{tag}_{split}.jsonl"
    out_path.parent.mkdir(exist_ok=True)

    scores, invalid_cnt = [], 0
    t0 = time.time()
    with out_path.open("w", encoding="utf-8") as f:
        for row in tqdm(rows, desc=f"eval {tag} [{split}]"):
            raw = generate_one(model, tokenizer, build_messages(row["text"]), "cuda", max_new_tokens)
            pred = parse_prediction(raw)
            sc = score_one(pred, row["label"])
            scores.append(sc)
            invalid_cnt += bool(sc["invalid_values"])
            f.write(json.dumps({
                "id": row["id"], "raw_output": raw, "gold": row["label"], "pred": pred, "score": sc
            }, ensure_ascii=False) + "\n")

    elapsed = time.time() - t0
    agg = {k: float(np.mean([s[k] for s in scores])) for k in METRICS}
    agg["invalid_value_rows"] = invalid_cnt
    agg["eval_time_sec"] = round(elapsed, 1)
    agg["latency_ms"] = round(elapsed / len(rows) * 1000, 1)
    print(
        f"[{tag} | {split}] field_acc={agg['field_accuracy']:.3f} | valid_json={agg['valid_json']:.3f} | "
        f"exact={agg['exact_match']:.3f} | prod={agg['acc_product']:.3f} | prob={agg['acc_problem_type']:.3f} | "
        f"req={agg['acc_customer_request']:.3f} | lang={agg['acc_language']:.3f} | "
        f"out_of_set={invalid_cnt} | {agg['latency_ms']} ms/req"
    )
    return agg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--r", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--qlora", action="store_true")
    ap.add_argument("--eval_splits", nargs="+", choices=["val", "test"], default=["val"])
    args = ap.parse_args()

    set_seed(args.seed)
    method = "qlora" if args.qlora else "lora"
    tag = f"{method}_r{args.r}_seed{args.seed}"

    # FIX: настоящий bf16 только на Ampere+ (compute capability >= 8).
    # На Tesla T4 (7.5) — float16, иначе bf16 эмулируется и обучение идёт в 5-6 раз медленнее.
    use_bf16 = torch.cuda.get_device_capability(0)[0] >= 8
    dtype = torch.bfloat16 if use_bf16 else torch.float16
    print(f"Run: {tag} | GPU: {torch.cuda.get_device_name(0)} | dtype: {dtype}")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    tokenizer.pad_token = tokenizer.pad_token or tokenizer.eos_token
    train_ds = SFTDataset(load_jsonl("data/train/train.jsonl"), tokenizer)

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    if args.qlora:
        bnb = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=dtype,
        )
        model = AutoModelForCausalLM.from_pretrained(MODEL_ID, quantization_config=bnb, device_map="auto")
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    else:
        model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=dtype).to("cuda")
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()

    model.config.use_cache = False
    model = get_peft_model(model, LoraConfig(
        r=args.r, lora_alpha=args.r * 2, lora_dropout=0.05,
        bias="none", task_type="CAUSAL_LM", target_modules=TARGET_MODULES,
    ))

    # FIX: обучаемые параметры LoRA держим в fp32, чтобы GradScaler не упал при fp16.
    for param in model.parameters():
        if param.requires_grad:
            param.data = param.data.float()

    trainable, total = model.get_nb_trainable_parameters()
    print(f"Trainable: {trainable:,} / {total:,} ({100 * trainable / total:.2f}%)")

    adapter_dir = Path("adapters") / tag
    trainer = Trainer(
        model=model,
        train_dataset=train_ds,
        data_collator=make_collator(tokenizer.pad_token_id),
        args=TrainingArguments(
            output_dir=str(adapter_dir / "tmp"),
            num_train_epochs=args.epochs,
            per_device_train_batch_size=4,
            gradient_accumulation_steps=4,
            learning_rate=args.lr,
            warmup_steps=10,
            lr_scheduler_type="cosine",
            weight_decay=0.01,
            fp16=not use_bf16,
            bf16=use_bf16,
            optim="paged_adamw_8bit" if args.qlora else "adamw_torch",
            logging_steps=15,
            save_strategy="no",
            report_to="none",
            seed=args.seed,
        ),
    )

    t0 = time.time()
    out = trainer.train()
    train_time = round(time.time() - t0, 1)
    peak_vram = round(torch.cuda.max_memory_allocated() / 1024**3, 2)
    print(f"Done in {train_time}s | loss={out.training_loss:.4f} | peak_vram={peak_vram} GB")

    adapter_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(adapter_dir)

    meta = {
        "tag": tag, "method": method, "r": args.r, "seed": args.seed,
        "trainable_params": trainable, "total_params": total,
        "train_loss": round(float(out.training_loss), 4),
        "train_time_sec": train_time, "peak_vram_gb": peak_vram, "eval": {},
    }
    for sp in args.eval_splits:
        path = "data/val/val_gold.jsonl" if sp == "val" else "data/test/test_gold.jsonl"
        meta["eval"][sp] = evaluate(model, tokenizer, load_jsonl(path), sp, tag)

    Path("runs").mkdir(exist_ok=True)
    (Path("runs") / f"{tag}.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()