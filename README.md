# DSSC5113 Final Project — Option C

Research question: Which adaptation gives the best quality per unit of compute
for Kazakh and Russian customer complaints: prompting, LoRA, or LoRA with 4-bit
quantization?

Hypothesis (written before experiments): LoRA on a <=1.5B instruct model beats
3-5-shot prompting on 4-field exact-match accuracy and valid-JSON rate, especially
on kk/mixed complaints. QLoRA cuts peak GPU memory with a small accuracy drop.

Model: Qwen/Qwen2.5-1.5B-Instruct.

Output schema (closed set):
product: electronics|accessories|clothing|footwear|cosmetics|home_appliance|home_goods|food_drink|auto_goods|kids_goods|other|unknown
problem_type: damaged|wrong_item|late_delivery
customer_request: refund|replacement|compensation|delivery_update|complaint_only
language: kk|ru|mixed

Rules: invalid JSON = 0 on all 4 fields. Values normalized (lower, spaces->underscores).
problem_type priority if multiple: damaged > wrong_item > late_delivery.

Splits: test = 158 real complaints, hand-labeled, frozen before training.
val = held-out real complaints from KazSAnDRA/RuReviews. train = KazSAnDRA + RuReviews
+ tagged synthetic (is_synthetic: true). No synthetic in val/test.

Leakage check: exact match + TF-IDF char n-gram (3-5) cosine >= 0.90 flagged.