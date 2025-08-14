# Translation Evaluation Results

## de2en | Qwen2.5-14B-Instruct | metric: kl_divergence | key: 2
- **Avg BLEU**: 39.86
- **Avg ChrF++**: 66.81
- **Avg COMET**: 0.464

## de2en | Qwen2.5-14B-Instruct | metric: kl_divergence, gini | key: 24
- **Avg BLEU**: 39.83
- **Avg ChrF++**: 66.79
- **Avg COMET**: 0.459

## de2en | Qwen2.5-14B-Instruct | metric: perplexity, kl_divergence, gini | key: 124
- **Avg BLEU**: 39.75
- **Avg ChrF++**: 66.72
- **Avg COMET**: 0.461

## de2en | Qwen2.5-14B-Instruct | metric: kl_divergence, entropy | key: 23
- **Avg BLEU**: 39.82
- **Avg ChrF++**: 66.82
- **Avg COMET**: 0.457

## de2en | Qwen2.5-14B-Instruct | metric: entropy | key: 3
- **Avg BLEU**: 39.86
- **Avg ChrF++**: 66.89
- **Avg COMET**: 0.457

## de2en | Qwen2.5-14B-Instruct | metric: perplexity, entropy, gini | key: 134
- **Avg BLEU**: 39.99
- **Avg ChrF++**: 66.95
- **Avg COMET**: 0.453

## de2en | Qwen2.5-14B-Instruct | metric: perplexity | key: 1
- **Avg BLEU**: 39.21
- **Avg ChrF++**: 66.28
- **Avg COMET**: 0.459

## de2en | Qwen2.5-14B-Instruct | metric: perplexity, kl_divergence | key: 12
- **Avg BLEU**: 39.78
- **Avg ChrF++**: 66.83
- **Avg COMET**: 0.463

## de2en | Qwen2.5-14B-Instruct | metric: kl_divergence, entropy, gini | key: 234
- **Avg BLEU**: 39.80
- **Avg ChrF++**: 66.96
- **Avg COMET**: 0.453

## de2en | Qwen2.5-14B-Instruct | metric: perplexity, kl_divergence, entropy, gini | key: 1234
- **Avg BLEU**: 39.67
- **Avg ChrF++**: 66.73
- **Avg COMET**: 0.459

## de2en | Qwen2.5-14B-Instruct | metric: perplexity, kl_divergence, entropy | key: 123
- **Avg BLEU**: 39.52
- **Avg ChrF++**: 66.59
- **Avg COMET**: 0.464

## de2en | Qwen2.5-14B-Instruct | metric: perplexity, entropy | key: 13
- **Avg BLEU**: 39.40
- **Avg ChrF++**: 66.46
- **Avg COMET**: 0.459

## de2en | Qwen2.5-14B-Instruct | metric: gini | key: 4
- **Avg BLEU**: 39.61
- **Avg ChrF++**: 66.65
- **Avg COMET**: 0.455

## de2en | Qwen2.5-14B-Instruct | metric: entropy, gini | key: 34
- **Avg BLEU**: 39.76
- **Avg ChrF++**: 66.72
- **Avg COMET**: 0.460

## de2en | Qwen2.5-14B-Instruct | metric: perplexity, gini | key: 14
- **Avg BLEU**: 39.93
- **Avg ChrF++**: 66.95
- **Avg COMET**: 0.459

---
---

Let's summarize the **top scores** for each metric:

| Key   | Metrics Used                        | BLEU   | ChrF++ | COMET  |
|-------|-------------------------------------|--------|--------|--------|
| 134   | perplexity, entropy, gini           | 39.99  | 66.95  | 0.453  |
| 14    | perplexity, gini                    | 39.93  | 66.95  | 0.459  |
| 2     | kl_divergence                       | 39.86  | 66.81  | 0.464  |
| 3     | entropy                             | 39.86  | 66.89  | 0.457  |
| 12    | perplexity, kl_divergence           | 39.78  | 66.83  | 0.463  |
| 234   | kl_divergence, entropy, gini        | 39.80  | 66.96  | 0.453  |
| 34    | entropy, gini                       | 39.76  | 66.72  | 0.460  |

### **Metric-by-metric bests:**
- **Highest BLEU:** 39.99 (`134`)
- **Highest ChrF++:** 66.96 (`234` and `14` and `134`)
- **Highest COMET:** 0.464 (`2` and `123`)

### **Analysis:**

- **Key 134** (`perplexity, entropy, gini`) has the **highest BLEU** (39.99) and is tied for **highest ChrF++** (66.95), but its COMET (0.453) is not the highest.
- **Key 14** (`perplexity, gini`) has almost the same BLEU (39.93), same ChrF++ (66.95), and a better COMET (0.459).
- **Key 2** (`kl_divergence`) has a slightly lower BLEU (39.86), lower ChrF++ (66.81), but the **highest COMET** (0.464).
- **Key 12** (`perplexity, kl_divergence`) is a good balance: BLEU (39.78), ChrF++ (66.83), COMET (0.463).

### **Conclusion:**

- If you **prioritize BLEU and ChrF++**, **Key 134** (`perplexity, entropy, gini`) is the best.
- If you **prioritize COMET** (which is a more semantic metric), **Key 2** (`kl_divergence`) is the best.
- If you want a **balance** (all metrics high, none the absolute best), **Key 14** (`perplexity, gini`) is a strong candidate.

#### **Overall Best (Balanced):**
**Key 14** (`perplexity, gini`) is likely the best overall:
- **BLEU:** 39.93 (very close to highest)
- **ChrF++:** 66.95 (tied for highest)
- **COMET:** 0.459 (second highest, only 0.005 below the best)

---

### **Final Recommendation:**
> **The best overall metric combination is: `perplexity, gini` (Key 14).**
