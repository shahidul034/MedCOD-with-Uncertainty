# Translation Evaluation Results

## ru2en | Qwen2.5-14B-Instruct | metric: kl_divergence | key: 2
- **Avg BLEU**: 37.83
- **Avg ChrF++**: 66.11
- **Avg COMET**: 0.445

## ru2en | Qwen2.5-14B-Instruct | metric: kl_divergence, gini | key: 24
- **Avg BLEU**: 37.84
- **Avg ChrF++**: 66.00
- **Avg COMET**: 0.451

## ru2en | Qwen2.5-14B-Instruct | metric: perplexity, kl_divergence, gini | key: 124
- **Avg BLEU**: 37.97
- **Avg ChrF++**: 66.20
- **Avg COMET**: 0.452

## ru2en | Qwen2.5-14B-Instruct | metric: kl_divergence, entropy | key: 23
- **Avg BLEU**: 38.03
- **Avg ChrF++**: 66.23
- **Avg COMET**: 0.448

## ru2en | Qwen2.5-14B-Instruct | metric: entropy | key: 3
- **Avg BLEU**: 37.61
- **Avg ChrF++**: 65.94
- **Avg COMET**: 0.450

## ru2en | Qwen2.5-14B-Instruct | metric: perplexity, entropy, gini | key: 134
- **Avg BLEU**: 38.01
- **Avg ChrF++**: 66.16
- **Avg COMET**: 0.445

## ru2en | Qwen2.5-14B-Instruct | metric: perplexity | key: 1
- **Avg BLEU**: 37.32
- **Avg ChrF++**: 65.87
- **Avg COMET**: 0.447

## ru2en | Qwen2.5-14B-Instruct | metric: perplexity, kl_divergence | key: 12
- **Avg BLEU**: 37.61
- **Avg ChrF++**: 65.85
- **Avg COMET**: 0.450

## ru2en | Qwen2.5-14B-Instruct | metric: kl_divergence, entropy, gini | key: 234
- **Avg BLEU**: 37.35
- **Avg ChrF++**: 65.91
- **Avg COMET**: 0.446

## ru2en | Qwen2.5-14B-Instruct | metric: perplexity, kl_divergence, entropy, gini | key: 1234
- **Avg BLEU**: 37.69
- **Avg ChrF++**: 66.04
- **Avg COMET**: 0.449

## ru2en | Qwen2.5-14B-Instruct | metric: perplexity, kl_divergence, entropy | key: 123
- **Avg BLEU**: 37.85
- **Avg ChrF++**: 66.28
- **Avg COMET**: 0.449

## ru2en | Qwen2.5-14B-Instruct | metric: perplexity, entropy | key: 13
- **Avg BLEU**: 37.52
- **Avg ChrF++**: 66.00
- **Avg COMET**: 0.451

## ru2en | Qwen2.5-14B-Instruct | metric: gini | key: 4
- **Avg BLEU**: 37.72
- **Avg ChrF++**: 66.00
- **Avg COMET**: 0.445

## ru2en | Qwen2.5-14B-Instruct | metric: entropy, gini | key: 34
- **Avg BLEU**: 37.95
- **Avg ChrF++**: 66.13
- **Avg COMET**: 0.449

## ru2en | Qwen2.5-14B-Instruct | metric: perplexity, gini | key: 14
- **Avg BLEU**: 37.91
- **Avg ChrF++**: 66.24
- **Avg COMET**: 0.447


---
---

### **Top Scores by Metric**

| Key   | Metrics Used                        | BLEU   | ChrF++ | COMET  |
|-------|-------------------------------------|--------|--------|--------|
| 23    | kl_divergence, entropy              | 38.03  | 66.23  | 0.448  |
| 134   | perplexity, entropy, gini           | 38.01  | 66.16  | 0.445  |
| 124   | perplexity, kl_divergence, gini     | 37.97  | 66.20  | 0.452  |
| 34    | entropy, gini                       | 37.95  | 66.13  | 0.449  |
| 14    | perplexity, gini                    | 37.91  | 66.24  | 0.447  |
| 123   | perplexity, kl_divergence, entropy  | 37.85  | 66.28  | 0.449  |
| 24    | kl_divergence, gini                 | 37.84  | 66.00  | 0.451  |
| 2     | kl_divergence                       | 37.83  | 66.11  | 0.445  |

#### **Metric-by-metric bests:**
- **Highest BLEU:** 38.03 (`23`)
- **Highest ChrF++:** 66.28 (`123`)
- **Highest COMET:** 0.452 (`124`)

---

### **Analysis**

- **Key 23** (`kl_divergence, entropy`) has the **highest BLEU** and very high ChrF++ and COMET.
- **Key 123** (`perplexity, kl_divergence, entropy`) has the **highest ChrF++** and very high BLEU and COMET.
- **Key 124** (`perplexity, kl_divergence, gini`) has the **highest COMET** and very high BLEU and ChrF++.
- **Key 24** (`kl_divergence, gini`) is also strong, with high COMET and BLEU.

---

### **Conclusion**

- **Key 124** (`perplexity, kl_divergence, gini`) is the **most balanced**:
  - **BLEU:** 37.97 (second best, only 0.06 below the highest)
  - **ChrF++:** 66.20 (third best, only 0.08 below the highest)
  - **COMET:** 0.452 (**best**)

- **Key 23** is best for BLEU, **Key 123** is best for ChrF++, but **Key 124** is top-3 in all and best for COMET.

---

## **Final Recommendation**

> **The best overall metric combination for ru2en is: `perplexity, kl_divergence, gini` (Key 124).**
>
> It achieves the highest COMET, and is among the best for BLEU and ChrF++, making it the most balanced and robust choice for this direction.