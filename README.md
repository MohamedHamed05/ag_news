# AG News Transformer Classifier

A transformer-based text classifier built **from scratch** in PyTorch for the AG News 4-class news topic classification task.

> Course: Selected Topics in AI — 2025/2026 | BFCAI

---

## Task

Classify news articles into one of four categories:

| Label | Class |
|-------|-------|
| 0 | World |
| 1 | Sports |
| 2 | Business |
| 3 | Sci/Tech |

Dataset: [AG News](https://huggingface.co/datasets/sh0416/ag_news) — 120k train / 7.6k test, perfectly class-balanced.

---

## Model Architecture

```
Token IDs [B, T]
    → Embedding [B, T, d_model]
    → + Positional Encoding
    → Encoder Block × N  (Pre-Layer Norm)
         x = x + MHA(LayerNorm(x))
         x = x + FFN(LayerNorm(x))
    → Global Average Pooling [B, d_model]
    → Linear(d_model, 4)  →  logits
```

**Multi-Head Attention** uses per-head projection: each head independently projects `d_model → d_head` via its own `W_Q`, `W_K`, `W_V`. Head outputs are concatenated and projected back via `W_O: Linear(h * d_head, d_model)`.

