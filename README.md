# KZ / RU E-commerce Complaint Triage — DSSC5113 Final Project (Option C)

**Author:** Dias Mombekov  
**Course:** DSSC5113 — Deep Learning (KBTU)  
**Model:** `Qwen/Qwen2.5-1.5B-Instruct` + LoRA (`r=32`) / 4-bit QLoRA (`r=32`)

**Links:**
- GitHub: [https://github.com/Dias21B030874/deep_learning_final](https://github.com/Dias21B030874/deep_learning_final)
- Adapter: [https://huggingface.co/Saidy/qwen25-1.5b-kz-ru-complaints](https://huggingface.co/Saidy/qwen25-1.5b-kz-ru-complaints)
- Demo: [https://huggingface.co/spaces/Saidy/qwen25-15b-complaints-demo](https://huggingface.co/spaces/Saidy/qwen25-15b-complaints-demo)

---

## 1. Research Question & Hypothesis

**RQ:** Which adaptation gives the best structured-extraction quality per unit of compute for Kazakh, Russian, and mixed-language e-commerce complaints on a ≤1.5B LLM: few-shot prompting, LoRA, or 4-bit QLoRA?

**Hypothesis (written before experiments):** Few-shot prompting will struggle with strict closed-schema adherence, `kk`/`ru`/`mixed` boundaries, and hallucinated `product`/`customer_request` values. LoRA (rank selected on val between 8 and 32) will substantially improve field-averaged exact-match accuracy and reduce JSON hallucinations. QLoRA will cut peak GPU VRAM at the cost of a small quality and schema-stability drop.

---

## 2. Task & Two-Stage System Design

- **Input:** customer complaint about damaged, wrong, or late goods in `kk`, `ru`, or `mixed`.
- **Stage 1 (LLM):** strict 4-field JSON: `product`, `problem_type`, `customer_request`, `language`.
- **Stage 2 (template):** polite reply generated deterministically from parsed JSON fields. This eliminates free-text reply hallucinations (invented tracking numbers, unauthorized refund promises). `kk` → Kazakh template; `ru`/`mixed` → Russian template.

---

## 3. Data, Splits, Leakage, Privacy

| Split | Size | Synthetic | Sources | Language (`ru`/`kk`/`mixed`) | Problem (`damaged`/`late`/`wrong`) |
| :--- | :---: | :---: | :--- | :---: | :---: |
| Train | 580 | 237 synthetic (`is_synthetic: true`), 343 real | KazSAnDRA + RuReviews + synthetic | 379 / 116 / 85 | 225 / 180 / 175 |
| Val | 98 | 0% | RuReviews (83) + KazSAnDRA (15) | 83 / 14 / 1 | 32 / 36 / 30 |
| Test | 158 | 0% | 2GIS (68) + Kaspi (65) + Wildberries (25) | 127 / 19 / 12 | 69 / 66 / 23 |

- **Test frozen before training:** `test_gold.jsonl` committed in `ea72e69` ("DLF-0001 final testset") on 2026-12-20; `git log -- data/test/test_gold.jsonl` shows this single commit before any training run, never modified afterwards.
- **Leakage prevention:** Test sources (`2GIS`, `Kaspi`, `Wildberries`) are completely disjoint from Train/Val sources (`KazSAnDRA`, `RuReviews`, synthetic). Across all splits, exact duplicates and near-duplicates (TF-IDF char n-gram 3–5 cosine ≥ 0.90) were removed so Train and Val have zero overlapping or near-duplicate reviews.
- **PII:** phone numbers, street addresses, and tracking numbers scrubbed to `[PHONE]`, `[ADDRESS]`, `[TRACK_NUMBER]`; no personal names or order IDs in the repository.
- **Sources:** Kaspi.kz, Wildberries, 2GIS, KazSAnDRA, RuReviews.

---

## 4. Schema, Normalization, Labeling Rules

**Closed label sets:**
- `problem_type`: `damaged` | `wrong_item` | `late_delivery`
- `language`: `kk` | `ru` | `mixed`
- `customer_request`: `refund` | `replacement` | `compensation` | `delivery_update` | `complaint_only`
- `product`: `electronics` | `accessories` | `clothing` | `footwear` | `cosmetics` | `home_appliance` | `home_goods` | `food_drink` | `auto_goods` | `kids_goods` | `other` | `unknown`

**Scoring & normalization rules:** invalid JSON scores `0` on all 4 fields; values normalized to lowercase with spaces mapped to underscores; identical scoring applied to every setup.

**Ambiguous cases:**
- Multiple problems in one review → primary/most severe defect (`damaged` > `wrong_item` > `late_delivery`).
- Already completed return (`спасибо, что принял возврат`) → `complaint_only`; active request (`как вернуть?`, `верните деньги`) → `refund`.
- Generic `товар`/`посылка`/`зат` without a named item → `unknown`; concrete non-retail item (e.g., official document, DIY tool) → `other`.
- Lost parcel / unlocated pickup-point package → `late_delivery`.

**Labeled examples (`test_gold.jsonl`):**

| ID | Source | Excerpt | Gold JSON | Rule |
| :--- | :---: | :--- | :--- | :--- |
| `damaged_kk_01` | Kaspi | *"Бір тиіп бір тимейді зарядка."* | `{"product":"electronics","problem_type":"damaged","customer_request":"complaint_only","language":"kk"}` | Kazakh grammar + loanword *зарядка* → `kk` |
| `damaged_ru_52` | 2GIS | *"Мой товар пришёл сломанным... обеспечить меня необходимыми деталями..."* | `{"product":"unknown","problem_type":"damaged","customer_request":"replacement","language":"ru"}` | Generic *товар* → `unknown`; asks for parts → `replacement` |
| `wrong_item_ru_18` | 2GIS | *"1) заказал держатель для телефона на присоске... пришел держатель на воздуховод..."* | `{"product":"auto_goods","problem_type":"wrong_item","customer_request":"complaint_only","language":"ru"}` | Multi-issue review labeled by primary wrong-item complaint |
| `late_delivery_mixed_03` | 2GIS | *"кайырлы кун 23куны жеткен складка бугын 1 январь... кашан почтага алуга барамын срочно жиберсеныздер"* | `{"product":"unknown","problem_type":"late_delivery","customer_request":"delivery_update","language":"mixed"}` | KZ/RU code-switching + asks when to pick up → `delivery_update` |

---

## 5. Experiments & Results

### 5.1 Rank Selection (val, n=98, seed=42)

| Setup | `r` | Trainable params | Val `field_acc` | Val `exact` | Val `valid_json` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| LoRA `r=8` | 8 | 9,232,384 | 0.857 | 0.561 | 1.000 |
| LoRA `r=32` (chosen) | 32 | 36,929,536 | **0.913** | **0.721** | 1.000 |

### 5.2 Main Test Comparison (`test_gold.jsonl`, n=158, 3 seeds: 42, 43, 44)

| Setup | Trainable | `field_acc` | `exact` | `valid_json` | `json_halluc` | `format_err` | `lang_mismatch` | Peak VRAM | Latency/req | Train time |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Few-shot | 0 | 0.566 ± 0.034 | 0.103 ± 0.044 | 1.000 | 0.677 ± 0.124 | 0.063 ± 0.011 | 0.158 ± 0.023 | —¹ | —¹ | 0 s (no training) |
| LoRA `r=32` | 36,929,536 | **0.881 ± 0.014** | **0.646 ± 0.022** | 1.000 | **0.087 ± 0.031** | **0.002 ± 0.004** | **0.067 ± 0.004** | 7.24 GB | **2599 ms** | **399.6 s** |
| QLoRA `r=32` | 36,929,536 | 0.871 ± 0.006 | 0.614 ± 0.011 | 1.000 | 0.114 ± 0.023 | 0.015 ± 0.007 | 0.067 ± 0.004 | **6.17 GB** | 3448 ms | 536.3 s |

¹ Few-shot is not trained; `peak_vram_gb` and `latency_ms` were not recorded for the few-shot runs (empty columns in `experiments/experiment_log.csv`, no `runs/fewshot_*.json`). Rows for LoRA/QLoRA come from `runs/*.json`.

- **Main comparison (LoRA `r=32` vs Few-shot, paired bootstrap 95% CI over 158 test complaints):** `field_acc` `+0.3149 [0.2822, 0.3486]`, p < 0.0001; `exact` `+0.5422 [0.4705, 0.6139]`, p < 0.0001.
- **LoRA `r=32` vs QLoRA `r=32`:** `field_acc` `+0.0105 [0.0005, 0.0216]`, p = 0.041; `exact` `+0.0316 [-0.0042, 0.0675]`, p = 0.089 (CI includes 0 → not significant).

---

## 6. Hallucination Rubric & Audit

**Rubric (`src/audit_hallucinations.py`):**
- `json_hallucination` = unsupported request (`complaint_only` → action) OR fabricated product (`unknown` → concrete category).
- `format_error` = invalid JSON OR out-of-set enum value.
- `lang_mismatch` = `pred.language != gold.language`.
- Reply-level criteria are not applicable because Stage 2 replies are generated by a deterministic template with no free-text generation.

**Automated audit summary (3 seeds × 158 = 474 predictions per setup):**
- **Few-shot:** 262 unsupported requests, 154 fabricated products, 30 out-of-set values (0 invalid JSON). Rate `0.677 ± 0.124`.
- **LoRA `r=32`:** 32 unsupported requests, 14 fabricated products, 1 out-of-set value (0 invalid JSON). Rate `0.087 ± 0.031` (~7.8× lower than few-shot).
- **QLoRA `r=32`:** 42 unsupported requests, 16 fabricated products, 7 out-of-set values (0 invalid JSON). Rate `0.114 ± 0.023`.

**Manual audit (`results/hallucination_manual.csv`, 30 rows):** inspected the first 30 non-exact-match predictions of `lora_r32_seed42_test.jsonl` (error subset, not a uniform test sample): 7/30 genuine hallucinations (3 unsupported request, 3 fabricated product, 1 both) and 23/30 non-hallucination classification or language-boundary errors.

---

## 7. Per-Language Error Analysis (`LoRA r=32`, seed 42; overall `field_acc=0.889`, `exact=0.658`)

| Language | `n` | `field_acc` | `exact` | `product` | `problem` | `request` | `lang` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `ru` | 127 | 0.931 | 0.732 | 0.858 | 0.921 | 0.945 | 1.000 |
| `kk` | 19 | 0.842 | 0.526 | 0.842 | 0.789 | 0.737 | 1.000 |
| `mixed` | 12 | 0.521 | 0.083 | 0.500 | 0.833 | 0.667 | 0.083 |

**Main failure causes:** `mixed` is severely under-represented (12/158 test, 1/98 val) and collapses to `kk` in 11/12 test cases; the closed 3-class `problem_type` forces general negative complaints without a physical defect into `damaged`; past-tense mentions of returns occasionally trigger `refund`; rare categories (`other`, `home_goods`, `auto_goods`) often fall back to `unknown`.

---

## 8. Negative Result: 4-bit QLoRA Trade-off

4-bit NF4 QLoRA (`r=32`) cuts peak VRAM by 1.07 GB (`7.24 → 6.17 GB`, −14.8%) but underperforms standard fp16 LoRA (`r=32`) across every other axis: `field_accuracy` drops by 1.05 pp (`p=0.041`), `exact_match` difference is not significant (`CI includes 0`, `p=0.089`), `json_hallucination_rate` rises (`0.087 → 0.114`), `format_error_rate` rises 7.5× (`0.002 → 0.015`), inference latency increases by `+849 ms` (`2599 → 3448 ms`), and training takes `+136.7 s` longer (`399.6 → 536.3 s`) due to 4-bit dequantization overhead. On ≤1.5B models that already fit on a single free GPU, standard LoRA dominates QLoRA.

---

## 9. Repository Structure

```text
deep_learning_final/
├── .github/workflows/ci.yml
├── app.py
├── data/
├── experiments/experiment_log.csv
├── predictions/
├── results/
│   ├── hallucination_audit.csv
│   ├── hallucination_summary.csv
│   └── hallucination_manual.csv
├── runs/
├── src/
│   ├── audit_hallucinations.py
│   ├── demo.py
│   ├── eval.py
│   ├── prompting.py
│   ├── run_fewshot.py
│   └── train_lora.py
├── tests/
├── requirements.txt
└── README.md
```

---

## 10. Reproducibility & Demo

- **Training:** single NVIDIA Tesla T4 (16 GB, fp16 path in `src/train_lora.py`); seeds 42/43/44.
- **Install:** `pip install -r requirements.txt`
- **Tests:** `ruff check src/ tests/ && pytest tests/ -v`
- **Eval:** `python3 src/eval.py`
- **Audit:** `python3 src/audit_hallucinations.py`
- **Demo:** `python3 src/demo.py --examples`
- **Hosted Space:** HF ZeroGPU quota applies; local CLI is offline fallback.

---

## 11. AI-Use Statement

Chat-based AI (Gemini) used for debugging, documentation structure, and review of audit logic. No autonomous coding agents. All data, training, predictions, metrics, and code executed and verified by the author. Also used Chat-based AI (Deepseek) for validating work done with Gemini.