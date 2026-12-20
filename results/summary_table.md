# Evaluation Summary

## VAL Split (mean ± std across seeds)

| Method | Seeds | Field Acc | Exact Match | Valid JSON | Product | Problem | Request | Lang | Out-of-set | Train (s) | VRAM (GB) | Latency (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Few-Shot (k=5) | 3 | 0.593 ± 0.035 | 0.099 ± 0.030 | 1.000 ± 0.000 | 0.582 ± 0.135 | 0.534 ± 0.012 | 0.367 ± 0.061 | 0.888 ± 0.035 | 6.7 ± 1.5 | — | — | — |
| LoRA (r=8) | 1 | 0.857 | 0.561 | 1.000 | 0.878 | 0.857 | 0.704 | 0.990 | 2.0 | 394.8 | 6.74 | 2516.5 |
| LoRA (r=32) | 3 | 0.913 ± 0.003 | 0.721 ± 0.016 | 1.000 ± 0.000 | 0.888 ± 0.000 | 0.901 ± 0.012 | 0.874 ± 0.021 | 0.990 ± 0.000 | 0.3 ± 0.6 | 399.6 ± 0.3 | 7.24 ± 0.00 | 2557.5 ± 39.1 |
| QLoRA 4-bit (r=32) | 3 | 0.904 ± 0.008 | 0.677 ± 0.024 | 1.000 ± 0.000 | 0.881 ± 0.012 | 0.891 ± 0.006 | 0.854 ± 0.030 | 0.990 ± 0.000 | 0.3 ± 0.6 | 536.3 ± 1.2 | 6.17 ± 0.01 | 3464.6 ± 98.1 |

## TEST Split (mean ± std across seeds)

| Method | Seeds | Field Acc | Exact Match | Valid JSON | Product | Problem | Request | Lang | Out-of-set | Train (s) | VRAM (GB) | Latency (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Few-Shot (k=5) | 3 | 0.566 ± 0.034 | 0.103 ± 0.044 | 1.000 ± 0.000 | 0.445 ± 0.146 | 0.587 ± 0.037 | 0.392 ± 0.056 | 0.842 ± 0.023 | 10.0 ± 1.7 | — | — | — |
| LoRA (r=32) | 3 | 0.881 ± 0.014 | 0.646 ± 0.022 | 1.000 ± 0.000 | 0.827 ± 0.004 | 0.863 ± 0.038 | 0.903 ± 0.026 | 0.932 ± 0.004 | 0.3 ± 0.6 | 399.6 ± 0.3 | 7.24 ± 0.00 | 2599.4 ± 69.5 |
| QLoRA 4-bit (r=32) | 3 | 0.871 ± 0.006 | 0.614 ± 0.011 | 1.000 ± 0.000 | 0.819 ± 0.007 | 0.842 ± 0.011 | 0.890 ± 0.024 | 0.932 ± 0.004 | 2.3 ± 1.2 | 536.3 ± 1.2 | 6.17 ± 0.01 | 3447.7 ± 93.4 |

## Paired Bootstrap 95% CI on TEST (10,000 resamples, seed-averaged per item)

| Comparison | Metric | Δ Mean | 95% CI | p-value |
| :--- | :--- | :---: | :---: | :---: |
| LoRA r=32 vs Few-Shot | `field_accuracy` | +0.3149 | [+0.2822, +0.3486] | 0.0000 |
| LoRA r=32 vs Few-Shot | `exact_match` | +0.5422 | [+0.4705, +0.6139] | 0.0000 |
| QLoRA r=32 vs Few-Shot | `field_accuracy` | +0.3043 | [+0.2711, +0.3386] | 0.0000 |
| QLoRA r=32 vs Few-Shot | `exact_match` | +0.5105 | [+0.4409, +0.5802] | 0.0000 |
| LoRA r=32 vs QLoRA r=32 | `field_accuracy` | +0.0105 | [+0.0005, +0.0216] | 0.0410 |
| LoRA r=32 vs QLoRA r=32 | `exact_match` | +0.0316 | [-0.0042, +0.0675] | 0.0886 |

## TEST Breakdown by Language Slice (field_accuracy, mean ± std over 3 seeds)

| Method | `kk` (n=19) | `mixed` (n=12) | `ru` (n=127) |
| :--- | :---: | :---: | :---: |
| Few-Shot (k=5) | 0.338 ± 0.053 | 0.312 ± 0.000 | 0.625 ± 0.048 |
| LoRA (r=32) | 0.825 ± 0.020 | 0.535 ± 0.084 | 0.923 ± 0.009 |
| QLoRA 4-bit (r=32) | 0.829 ± 0.000 | 0.535 ± 0.043 | 0.909 ± 0.005 |

## Top Confusions on TEST (`lora_r32_seed42`, 54/158 rows with ≥1 error)

- **product:** `other` → `unknown` (3), `home_goods` → `unknown` (3), `electronics` → `unknown` (3), `clothing` → `unknown` (2), `accessories` → `electronics` (2)
- **problem_type:** `late_delivery` → `damaged` (9), `damaged` → `late_delivery` (3), `late_delivery` → `wrong_item` (2), `damaged` → `wrong_item` (1), `wrong_item` → `late_delivery` (1)
- **customer_request:** `complaint_only` → `refund` (9), `complaint_only` → `delivery_update` (3), `refund` → `complaint_only` (2), `delivery_update` → `complaint_only` (2)
- **language:** `mixed` → `kk` (11)
