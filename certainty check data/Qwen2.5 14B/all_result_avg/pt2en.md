# Translation Evaluation Results

## pt2en | Qwen2.5-14B-Instruct | metric: kl_divergence | key: 2
- **Avg BLEU**: 46.99
- **Avg ChrF++**: 70.90
- **Avg COMET**: 0.407

## pt2en | Qwen2.5-14B-Instruct | metric: kl_divergence, gini | key: 24
- **Avg BLEU**: 47.04
- **Avg ChrF++**: 70.97
- **Avg COMET**: 0.421

## pt2en | Qwen2.5-14B-Instruct | metric: perplexity, kl_divergence, gini | key: 124
- **Avg BLEU**: 47.17
- **Avg ChrF++**: 70.98
- **Avg COMET**: 0.418

## pt2en | Qwen2.5-14B-Instruct | metric: kl_divergence, entropy | key: 23
- **Avg BLEU**: 47.05
- **Avg ChrF++**: 70.95
- **Avg COMET**: 0.409

## pt2en | Qwen2.5-14B-Instruct | metric: entropy | key: 3
- **Avg BLEU**: 46.92
- **Avg ChrF++**: 70.75
- **Avg COMET**: 0.412

## pt2en | Qwen2.5-14B-Instruct | metric: perplexity, entropy, gini | key: 134
- **Avg BLEU**: 46.89
- **Avg ChrF++**: 70.85
- **Avg COMET**: 0.420

## pt2en | Qwen2.5-14B-Instruct | metric: perplexity | key: 1
- **Avg BLEU**: 46.78
- **Avg ChrF++**: 70.84
- **Avg COMET**: 0.422

## pt2en | Qwen2.5-14B-Instruct | metric: perplexity, kl_divergence | key: 12
- **Avg BLEU**: 47.04
- **Avg ChrF++**: 70.96
- **Avg COMET**: 0.416

## pt2en | Qwen2.5-14B-Instruct | metric: kl_divergence, entropy, gini | key: 234
- **Avg BLEU**: 46.74
- **Avg ChrF++**: 70.76
- **Avg COMET**: 0.415

## pt2en | Qwen2.5-14B-Instruct | metric: perplexity, kl_divergence, entropy, gini | key: 1234
- **Avg BLEU**: 46.87
- **Avg ChrF++**: 70.84
- **Avg COMET**: 0.410

## pt2en | Qwen2.5-14B-Instruct | metric: perplexity, kl_divergence, entropy | key: 123
- **Avg BLEU**: 46.92
- **Avg ChrF++**: 70.91
- **Avg COMET**: 0.417

## pt2en | Qwen2.5-14B-Instruct | metric: perplexity, entropy | key: 13
- **Avg BLEU**: 46.96
- **Avg ChrF++**: 70.88
- **Avg COMET**: 0.411

## pt2en | Qwen2.5-14B-Instruct | metric: gini | key: 4
- **Avg BLEU**: 46.69
- **Avg ChrF++**: 70.81
- **Avg COMET**: 0.419

## pt2en | Qwen2.5-14B-Instruct | metric: entropy, gini | key: 34
- **Avg BLEU**: 46.92
- **Avg ChrF++**: 70.87
- **Avg COMET**: 0.421

## pt2en | Qwen2.5-14B-Instruct | metric: perplexity, gini | key: 14
- **Avg BLEU**: 47.02
- **Avg ChrF++**: 70.96
- **Avg COMET**: 0.421


---

---

### **Top Scores by Metric**

| Key   | Metrics Used                        | BLEU   | ChrF++ | COMET  |
|-------|-------------------------------------|--------|--------|--------|
| 124   | perplexity, kl_divergence, gini     | 47.17  | 70.98  | 0.418  |
| 24    | kl_divergence, gini                 | 47.04  | 70.97  | 0.421  |
| 12    | perplexity, kl_divergence           | 47.04  | 70.96  | 0.416  |
| 14    | perplexity, gini                    | 47.02  | 70.96  | 0.421  |
| 23    | kl_divergence, entropy              | 47.05  | 70.95  | 0.409  |
| 3     | entropy                             | 46.92  | 70.75  | 0.412  |
| 1     | perplexity                          | 46.78  | 70.84  | 0.422  |
| 34    | entropy, gini                       | 46.92  | 70.87  | 0.421  |

#### **Metric-by-metric bests:**
- **Highest BLEU:** 47.17 (`124`)
- **Highest ChrF++:** 70.98 (`124`)
- **Highest COMET:** 0.422 (`1`)

---

### **Analysis**

- **Key 124** (`perplexity, kl_divergence, gini`) has the **highest BLEU** and **highest ChrF++**, and a very high COMET (0.418).
- **Key 24** (`kl_divergence, gini`) and **Key 14** (`perplexity, gini`) are also very strong, with BLEU and ChrF++ just below Key 124, and COMET slightly higher (0.421).
- **Key 1** (`perplexity`) has the **highest COMET** (0.422), but its BLEU and ChrF++ are lower than Key 124, Key 24, and Key 14.

---

### **Conclusion**

- **Key 124** (`perplexity, kl_divergence, gini`) is the **overall best**:
  - **BLEU:** 47.17 (**best**)
  - **ChrF++:** 70.98 (**best**)
  - **COMET:** 0.418 (**very high, just 0.004 below the highest**)

- **Key 24** and **Key 14** are also excellent, with slightly lower BLEU/ChrF++ but marginally higher COMET.

---

## **Final Recommendation**

> **The best overall metric combination for pt2en is: `perplexity, kl_divergence, gini` (Key 124).**
>
> It achieves the highest BLEU and ChrF++, and a very high COMET, making it the most balanced and robust choice for this direction.