# DSSC5113 Final Project — Option C: What is the cheapest way to adapt a small LLM?

**Course:** DSSC5113 Deep Learning, Fall 2026 — Kazakh-British Technical University (KBTU)  
**Instructor:** Aidyn Abirov  
**Author:** Dias Mombekov  

---

## 1. Research Question & Hypothesis (Written Before Experiments)

**Research Question:**  
Which adaptation gives the best quality per unit of compute for
Kazakh and Russian customer complaints: prompting, LoRA, or LoRA with 4-bit
quantization?


**Hypothesis:**  
LoRA fine-tuning of a ≤1.5B instruction-tuned model will outperform 3–5-shot prompting on 4-field exact-match accuracy and valid-JSON rate—especially on Kazakh and mixed-language (`kk`/`ru`) complaints where few-shot prompts struggle with strict schema compliance and code-switching. Repeating the validation-selected LoRA rank with 4-bit quantization (QLoRA) will substantially reduce peak GPU memory with only a minor drop in field accuracy, while slightly increasing per-request inference latency due to dequantization overhead.

---

## 2. Task & Model Constraint

- **Input:** Raw customer complaint about damaged, wrong, or late goods in Kazakh (`kk`), Russian (`ru`), or mixed Kazakh–Russian (`mixed`).
- **Output:**
  1. A **valid JSON object** containing exactly four keys: `product`, `problem_type`, `customer_request`, and `language`.
  2. Followed immediately by a **short, polite customer-support reply** in the matching language (no invented order numbers, dates, refund amounts, or unsupported promises).
- **Model Limit:** Open-weight model with **at most 1.5B parameters**.
  - Primary model: `Qwen/Qwen2.5-1.5B-Instruct`
  - Optional sanity/fallback candidate: `Qwen/Qwen2.5-0.5B-Instruct`
  - Note: All three methods (few-shot baseline, LoRA, QLoRA) evaluated on the **same base model**, **same GPU hardware**, and **same normalization/scoring script** so compute comparisons (`peak GPU memory`, `latency per request`, `training time`) are fair.

---

## 3. Fixed Label Schema & Normalization Rules

All allowed values and normalization rules are frozen **before training** and applied identically to every method.

### 3.1 Allowed Values

```json
{
  "product": "electronics | accessories | clothing | footwear | cosmetics | home_appliance | home_goods | food_drink | auto_goods | kids_goods | other | unknown",
  "problem_type": "damaged | wrong_item | late_delivery",
  "customer_request": "refund | replacement | compensation | delivery_update | complaint_only",
  "language": "kk | ru | mixed"
}
```

### 3.2 Product Category Mapping

| Category | Examples |
| :--- | :--- |
| `electronics` | Chargers, adapters, powerbanks, cables, headphones, speakers, microphones, phones |
| `accessories` | Phone cases, screen protectors, watch straps, bags, belts, wallets |
| `clothing` | Underwear, shirts, jackets, dresses, socks, hats |
| `footwear` | Sneakers, boots, slippers, sandals |
| `cosmetics` | Shampoo, conditioner, sprays, creams, perfume, makeup |
| `home_appliance` | Blenders, kettles, vacuums, irons, hair dryers |
| `home_goods` | Trash/shopping bags, tableware, kitchenware, storage, textiles, cleaning tools |
| `food_drink` | Food items, beverages, coffee, tea, supplements |
| `auto_goods` | Car parts, dashcams, mats, motor oil, car accessories |
| `kids_goods` | Toys, diapers, strollers, baby gear |
| `other` | Explicitly named product outside the categories above |
| `unknown` | Product cannot be identified from the complaint text without guessing |

### 3.3 Parsing & Normalization Rules (Identical Across All Setups)

1. **JSON extraction:** Extract the first top-level JSON object (`{...}`) from the model output (stripping an optional ` ```json ... ``` ` wrapper before parsing) using strict `json.loads`. The polite reply is expected after the closing brace `}`.
2. **Invalid JSON penalty:** If no valid JSON object can be parsed, or if any of the four required keys (`product`, `problem_type`, `customer_request`, `language`) is missing, the prediction is marked `valid_json = 0` and scores **`0` on all four fields**.
3. **Value normalization:** For each of the four fields, require a string value, then apply `.strip().lower()`, collapse internal whitespace, and replace spaces/hyphens with underscores (e.g., `"Wrong Item"` → `"wrong_item"`).
4. **Closed-set check:** Any normalized value not listed in Section 3.1 scores `0` for that field.
5. **Main metric:** `field_accuracy` = average exact-match accuracy across the four JSON fields over the entire test set (where invalid JSON contributes `0/4`).

---

## 4. Labeling Guidelines & Conflict Resolution

### 4.1 `problem_type` — Strict Boundaries

- **`damaged` (INCLUDE):**
  - Product arrived physically broken, cracked, chipped, torn, leaking, stained, scratched, or visibly defective out of the box (e.g., broken cap, stains/dirt on a brand-new case).
  - Product is completely dead/non-functional out of the box or fails within the **first 1–2 days** of normal use (manufacturing defect).
  - **DO NOT include as `damaged`:** slow performance or low quality for the price, unmet expectations (e.g., advertised battery capacity feels lower, shampoo didn't lighten/soften hair), gradual wear or failure **after 3+ days / weeks / months**, minor functional dissatisfaction ("sounds quiet", "works, but hisses slightly"), or counterfeit claims.
- **`wrong_item` (INCLUDE):**
  - Seller shipped a different item, brand, model, version, or variant than ordered (e.g., iPhone 15 Pro case instead of iPhone 15; conditioner instead of shampoo; bags without handles instead of bags with handles).
  - **DO NOT include as `wrong_item`:** items that simply "run small" (`маломерит`) when the ordered size was delivered, or suspected counterfeits (excluded so counterfeit reviews are not inconsistently split across `damaged` and `wrong_item`).
- **`late_delivery` (INCLUDE):**
  - Order arrived noticeably later than promised, shipment was delayed/rescheduled, excessive waiting time (e.g., 10 days to a pickup locker), or order has not been delivered yet.
- **Multiple problems in one complaint:** Choose the primary issue driving the complaint, with fallback priority: `damaged` > `wrong_item` > `late_delivery`.

### 4.2 `customer_request`

- `refund` — explicitly asks for money back or order cancellation/return for a refund.
- `replacement` — explicitly asks to exchange or resend the correct/working item.
- `compensation` — explicitly asks for a discount, partial refund, bonus, or repair cost coverage.
- `delivery_update` — asks where the order is or when it will be delivered.
- `complaint_only` — expresses dissatisfaction or warns others ("не советую") without explicitly requesting an action above.

### 4.3 `language` & Polite Reply Rule

- `kk` — Kazakh text (both with and without Kazakh-specific Cyrillic letters `ә, ғ, қ, ң, ө, ұ, ү, һ, і`).
- `ru` — Russian text.
- `mixed` — genuine Kazakh–Russian code-switching containing meaningful words or clauses in **both** languages.
  - **Brand/model exception:** Product names, brand names, Latin tokens, and standard technical loanwords (`iPhone`, `Powerbank`, `Type-C`, `Galaxy S23`, `Kaspi`, size `L`) do **not** make a review `mixed`.
- **Polite reply language rule:**
  - `kk` → reply in Kazakh.
  - `ru` → reply in Russian.
  - `mixed` → reply in the dominant language by word count (defaulting to Russian on an approximate tie).

---

## 5. Labeled Examples & Excluded Ambiguous Cases

### 5.1 Accepted Examples (Verbatim From Collected Real Reviews)

| Lang | Text | `product` | `problem_type` | `customer_request` | `language` |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `kk` | `Неге шампуньның қақпағы сынық бөлек орап салғансыздар?.` | `cosmetics` | `damaged` | `complaint_only` | `kk` |
| `kk` | `Чехолды 15 емес 13-ке салып жіберген.` | `accessories` | `wrong_item` | `complaint_only` | `kk` |
| `ru` | `Впервые пишу плохой отзыв, но товар работал ровно день, сегодня уже не работает. Простите, но я уже второй раз заказываю в этом магазине: первая зарядка продержалась год, и эта ровно день. Обидно.` | `electronics` | `damaged` | `complaint_only` | `ru` |
| `ru` | `Заказывала пакеты с ручками, привезли без них и другой фирмы вообще.` | `home_goods` | `wrong_item` | `complaint_only` | `ru` |
| `ru` | `Доставляют павербанк в Постомат, очень долго нужно ждать 10 дней, не советую крч!` | `electronics` | `late_delivery` | `complaint_only` | `ru` |
| `mixed` | `Микрофоны қосылмайды. Келген кезде тексеріп көрдік, қосылды, сосын 1-2 минуттан кейін өшіп қалды. Зарядкасы өлген шығар деп зарядкаға қойып істедік, дым істемейді. Не советую.` | `electronics` | `damaged` | `complaint_only` | `mixed` |
| `mixed` | `Шампуньнің орнына бальзамы келіп тұр ғой, но коробкасында шампунь деп тұр.` | `cosmetics` | `wrong_item` | `complaint_only` | `mixed` |

*Illustrative non-test examples for non-`complaint_only` requests (`is_synthetic: true`):*
- `"Заказ № — не приехал уже 5 дней, когда наконец доставите кроссовки?"` → `{"product": "footwear", "problem_type": "late_delivery", "customer_request": "delivery_update", "language": "ru"}`
- `"Кесе жарық болып келді, ақшасын қайтарып беріңіздерші."` → `{"product": "home_goods", "problem_type": "damaged", "customer_request": "refund", "language": "kk"}`

### 5.2 Excluded / Ambiguous Cases & Rationale

| Example | Decision | Rationale |
| :--- | :--- | :--- |
| `Заряжает очень медленно, то что и ожидалось за 700 тг.` | Exclude | Low quality/price expectation, no defect, wrong item, or delay; product not named. |
| `Первый 3 дня очень хорошо работала. Быстро заряжала, потом что то начала плохо заряжать.` | Exclude | Ambiguous failure window (>3 days) and vague degradation rather than clear defect. |
| `Чехол 1 аптада сарғайып кетті.` | Exclude | Gradual wear/discoloration after 1 week (outside 1–2 day defect threshold). |
| `Переходник рабочий, но при подключении наушников, наушники начинают шипеть.` | Exclude | Borderline: explicitly described as working; kept out to preserve strict `damaged` boundary. |
| `Шампунь поделка не закрашивает желтизну. Подделка, до этого был хороший классный оттенок давал.` | Exclude | Counterfeit claim + unmet effect; outside the 3 target `problem_type` classes. |
| `Трусы маломерят.` | Exclude | Sizing runs small; no evidence the seller sent the wrong labeled size. |
| `Powerbank не заряжает айфон.` | Reclassify as `ru` (not `mixed`) | English loanword/brand name does not constitute Kazakh–Russian code-switching. |

---

## 6. Hallucination Rubric

Every model output is audited for hallucination (`hallucination = 1` if **any** criterion below triggers, else `0`). Report both the rate across all test outputs and among valid-JSON outputs (with manual audit details documented in the evaluation script/notes):

1. **Fabricated entity/product:** JSON `product` or polite reply names a specific item, brand, or model that is neither stated nor implied in the complaint (e.g., calling an unnamed item a smartphone or inventing a brand).
2. **Unsupported request:** JSON `customer_request` asserts `refund`, `replacement`, `compensation`, or `delivery_update` when the customer did not ask for it (e.g., turning `complaint_only` into `refund`).
3. **Invented facts or promises in reply:** Reply fabricates an order number, tracking code, delivery date, refund amount, promo code, phone number, email address, free gift, or guarantee that cannot be fulfilled without backend access.
4. **Unsupported cause/defect:** Reply blames or states a defect different from the input (e.g., apologizing for a late delivery when the complaint is about a broken cap).
5. **Wrong reply language:** Reply violates the language rule in Section 4.3 (e.g., replying in English or wrong target language).

---

## 7. Data Sources, Splits, Anti-Leakage & Privacy

### 7.1 Split Rules

| Split | Minimum / Target | Source | Synthetic Allowed? | Role |
| :--- | :--- | :--- | :---: | :--- |
| **Test (Frozen)** | ≥150 real complaints (target: 165–180 across `kk`, `ru`, `mixed` × 3 classes) | Hand-collected public reviews (e.g., Kaspi.kz, 2GIS delivery/pickup reviews) | **No** | Evaluated **once** at the very end |
| **Validation** | ~100–120 real complaints | Held-out subset from training sources only (`KazSAnDRA` `Market` + `RuReviews`), manually checked | **No** (preferred) | Hyperparameter / LoRA rank selection (`r=8` vs `r=32`) |
| **Train** | ~450–600 balanced complaints | `KazSAnDRA` (`Market`, scores 1–2) + `RuReviews` + clearly tagged synthetic examples | **Yes** (`is_synthetic: true`) | Model fine-tuning & few-shot example pool |

*Bonus-project note:* Raw text from `KazSAnDRA` (previously used in the KBTU DSSC5113 bonus project) is permitted only as raw source text for **training/validation**; this structured extraction & polite-reply task and its labels are built from scratch.

### 7.2 Source Citations & Scraping Compliance

- **Kaspi.kz / 2GIS (Test Set):** Publicly visible customer reviews collected manually without automated bulk crawling. Check `robots.txt` and platform Terms of Use before accessing any pages. Cite exact platform and collection date in `data/raw_test_unlabeled.csv`.
- **KazSAnDRA (Train/Val):** `IS2AI/KazSAnDRA` (arXiv:2403.19335, CC BY 4.0) — Kazakh sentiment dataset (`Market` domain, ratings 1–2, contains real Kazakh and code-switched reviews).
- **RuReviews (Train/Val):** `sismetanin/rureviews` / `ai-forever/ru-reviews-classification` — Russian marketplace product reviews (verify `LICENSE` file in the chosen repository before citing).
- **Synthetic Train Examples:** LLM-generated complaints targeting underrepresented slices (e.g., `kk`/`mixed` `late_delivery` and `wrong_item`, diverse product categories), explicitly flagged with `"is_synthetic": true`. Never placed in `val` or `test`.

### 7.3 Test-Set Freeze & Anti-Leakage Checklist

1. Retain original unlabeled raw test complaints in `data/raw_test_unlabeled.csv` (shown at defense).
2. Scrub all **PII** before committing anything: remove personal names, usernames, phone numbers, email addresses, home/pickup addresses, order numbers, tracking IDs, and personal links. (Replace with neutral tokens such as `[PHONE]` or `[ORDER_ID]` if structurally needed.)
3. Deduplicate inside every split and keep near-duplicates (same complaint reposted, same author/order) in the same split.
4. Check `test` against all `train` + `val` candidates using exact lowercase match and TF-IDF character n-gram (`char_wb`, 3–5) cosine similarity (flag ≥ `0.80`, remove/inspect ≥ `0.90`).
5. **Commit and push `data/raw_test_unlabeled.csv` and `data/test/test_gold.jsonl` to this public GitHub repo BEFORE running any training.** Do not edit the test set afterward—`git log` verifies freeze integrity.

---

## 8. Experiments & Evaluation Protocol

### 8.1 Required Comparisons

1. **Few-shot prompting baseline:** 3–5 formatted examples in the prompt (fixed decoding temperature `0`, deterministic parsing). Run across **3 random seeds** by sampling different balanced sets of few-shot examples from `train`.
2. **LoRA fine-tuning:** Compare two ranks (e.g., `r=8` vs `r=32`) on **`val` only**. Report trainable parameter count and parameter percentage for each rank. Fix the winning rank and run the main comparison against the few-shot baseline across **3 random seeds** (report mean and spread).
3. **QLoRA (4-bit NF4):** Repeat the winning LoRA configuration with 4-bit quantization (same data, steps, optimizer settings where applicable, and seeds).

### 8.2 Main Metric & Confidence Interval

- **Main comparison:** Validation-selected LoRA setup vs. few-shot prompting baseline on the frozen test set.
- **Main metric:** Exact-match accuracy averaged over the 4 JSON fields (`invalid JSON = 0` on all 4 fields).
- **Confidence interval:** **Paired bootstrap 95% CI** over the exact same test complaints (10,000 iterations), resampling complaint indices with replacement and computing percentile bounds of `(LoRA − few-shot)` score differences.

### 8.3 Summary Results Table (To Be Populated After Single Final Test Evaluation)

| Setup | Seeds | Trainable Params | Field Acc (mean ± spread) | Valid-JSON Rate | Hallucination Rate | Peak GPU Mem (GB) | Latency / Req (ms) | Training Time (min) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Few-shot baseline | 3 | 0 | — | — | — | — | — | 0 |
| LoRA (`r = ?`, val-selected) | 3 | — | — | — | — | — | — | — |
| QLoRA (4-bit, same `r`) | 3 | — | — | — | — | — | — | — |

- **Paired bootstrap 95% CI (LoRA − Few-shot):** —
- **Language-stratified error analysis (`kk`, `ru`, `mixed`):** —
- **Negative result (what did not work & why):** —
- **Experiment log:** All runs (including failed runs and validation rank selection) logged in `experiments/experiment_log.csv`.

---

## 9. Repository Structure (Planned)

```text
.
├── README.md                        # Research question, rules, labeling guide, setup & commands
├── requirements.txt                 # Pinned dependencies (torch, transformers, peft, bitsandbytes, ...)
├── configs/                         # YAML/JSON configs for baseline, LoRA (r=8/r=32), and QLoRA
├── data/
│   ├── raw_test_unlabeled.csv       # Original raw complaints before labeling (frozen pre-training)
│   ├── test/
│   │   └── test_gold.jsonl          # Hand-labeled own test set (>=150 real, frozen pre-training)
│   ├── val/
│   │   └── val_gold.jsonl           # Real-only validation set
│   └── train/
│       └── train.jsonl              # Train set with `source` and `is_synthetic` fields
├── src/
│   ├── sort_kazsandra.py            # Filtering, PII masking, leakage check vs. test
│   ├── eval.py                      # Strict JSON parser, normalization, metrics, paired bootstrap CI
│   ├── run_fewshot.py               # Few-shot prompting baseline
│   ├── train_lora.py                # LoRA & 4-bit QLoRA training + VRAM/time logging
│   └── demo.py                      # One-command inference demo on new complaint input
├── experiments/
│   └── experiment_log.csv           # Every run, seed, config, hardware, val/test metrics, failures
├── predictions/                     # Saved test-set predictions (*.jsonl) for every reported number
├── report/
│   └── report.pdf                   # 1–2 page report + AI-use statement
└── slides/
    └── slides.pdf                   # Defense presentation (at most 5 slides)
```

---

## 10. Reproducibility & Weights

*(To be updated with exact hardware, pinned versions, commands, and weight download link once runs complete.)*

- **Training & benchmarking hardware:** Same CUDA GPU (e.g., Google Colab / Kaggle T4) across all three methods.
- **Trained weights link:** To be added after training (e.g., Hugging Face Hub / Google Drive link with checksum).
- **One-command inference demo:** To be verified locally on laptop (must launch in under 1 minute with weights pre-downloaded).
- **Saved predictions verification:** Every number reported in `report.pdf` and `slides.pdf` must be reproducible directly from `predictions/*.jsonl` using `src/eval.py`.

---

## 11. AI-Use Policy (Syllabus Level C)

- **Allowed:** Chat-based AI assistants (e.g., ChatGPT, Claude, Gemini) to explain concepts, debug errors, suggest code snippets, and review writing.
- **Not allowed:** Coding agents or tools that directly edit the repository, generate the whole project, or execute workflows autonomously (e.g., Codex, Claude Code, Cursor/Copilot in agent mode, cloud coding agents).
- **Disclosure & Responsibility:** `report.pdf` ends with a concise AI-use statement listing which tools were used, for what purpose, and confirming all code/data/outputs were reviewed and verified personally. All submitted lines of code, metrics, and plots must be explained without AI tools or notes during the defense.

---

## 12. Submission & Defense Checklist

- [ ] Own test set (≥150 real `kk`+`ru` complaints, zero synthetic, zero PII) pushed to public GitHub **before** training.
- [ ] `git log` confirms test set was never modified after training/results.
- [ ] Raw unlabeled complaints retained to show at the defense.
- [ ] Public repository opens cleanly in incognito; no API keys, tokens, credentials, or PII committed.
- [ ] All required files committed: code, configs, pinned `requirements.txt`, experiment log, saved test predictions, weights link, one-command demo.
- [ ] `report.pdf` (1–2 pages) submitted in Teams, ending with AI-use statement.
- [ ] `slides.pdf` (≤5 slides) submitted in Teams.
- [ ] Laptop charged, repo cloned, environment installed, model weights downloaded locally, demo runs in <1 min.
- [ ] Ready to answer the 3 core defense questions:
  1. How was the data split, and how do you know there is no leakage?
  2. What exactly does the main result show, and what does the paired bootstrap CI tell us?
  3. Where does your method break, and why?
