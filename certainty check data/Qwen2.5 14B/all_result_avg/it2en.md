# Translation Evaluation Results

## it2en | Qwen2.5-14B-Instruct | metric: kl_divergence | key: 2
- **Avg BLEU**: 33.20
- **Avg ChrF++**: 63.02
- **Avg COMET**: 0.431

## it2en | Qwen2.5-14B-Instruct | metric: kl_divergence, gini | key: 24
- **Avg BLEU**: 33.56
- **Avg ChrF++**: 63.34
- **Avg COMET**: 0.428

## it2en | Qwen2.5-14B-Instruct | metric: perplexity, kl_divergence, gini | key: 124
- **Avg BLEU**: 33.62
- **Avg ChrF++**: 63.33
- **Avg COMET**: 0.429

## it2en | Qwen2.5-14B-Instruct | metric: kl_divergence, entropy | key: 23
- **Avg BLEU**: 33.44
- **Avg ChrF++**: 63.04
- **Avg COMET**: 0.423

## it2en | Qwen2.5-14B-Instruct | metric: entropy | key: 3
- **Avg BLEU**: 33.73
- **Avg ChrF++**: 63.26
- **Avg COMET**: 0.427

## it2en | Qwen2.5-14B-Instruct | metric: perplexity, entropy, gini | key: 134
- **Avg BLEU**: 33.35
- **Avg ChrF++**: 63.16
- **Avg COMET**: 0.427

## it2en | Qwen2.5-14B-Instruct | metric: perplexity | key: 1
- **Avg BLEU**: 33.33
- **Avg ChrF++**: 63.11
- **Avg COMET**: 0.438

## it2en | Qwen2.5-14B-Instruct | metric: perplexity, kl_divergence | key: 12
- **Avg BLEU**: 33.47
- **Avg ChrF++**: 63.19
- **Avg COMET**: 0.428

## it2en | Qwen2.5-14B-Instruct | metric: kl_divergence, entropy, gini | key: 234
- **Avg BLEU**: 33.44
- **Avg ChrF++**: 63.20
- **Avg COMET**: 0.425

## it2en | Qwen2.5-14B-Instruct | metric: perplexity, kl_divergence, entropy, gini | key: 1234
- **Avg BLEU**: 33.30
- **Avg ChrF++**: 63.05
- **Avg COMET**: 0.420

## it2en | Qwen2.5-14B-Instruct | metric: perplexity, kl_divergence, entropy | key: 123
- **Avg BLEU**: 33.48
- **Avg ChrF++**: 63.17
- **Avg COMET**: 0.426

## it2en | Qwen2.5-14B-Instruct | metric: perplexity, entropy | key: 13
- **Avg BLEU**: 33.67
- **Avg ChrF++**: 63.38
- **Avg COMET**: 0.429

## it2en | Qwen2.5-14B-Instruct | metric: gini | key: 4
- **Avg BLEU**: 33.51
- **Avg ChrF++**: 63.22
- **Avg COMET**: 0.434

## it2en | Qwen2.5-14B-Instruct | metric: entropy, gini | key: 34
- **Avg BLEU**: 33.38
- **Avg ChrF++**: 63.35
- **Avg COMET**: 0.427

## it2en | Qwen2.5-14B-Instruct | metric: perplexity, gini | key: 14
- **Avg BLEU**: 33.69
- **Avg ChrF++**: 63.51
- **Avg COMET**: 0.430


---

---

### **Top Scores by Metric**

| Key   | Metrics Used                        | BLEU   | ChrF++ | COMET  |
|-------|-------------------------------------|--------|--------|--------|
| 3     | entropy                             | 33.73  | 63.26  | 0.427  |
| 14    | perplexity, gini                    | 33.69  | 63.51  | 0.430  |
| 13    | perplexity, entropy                 | 33.67  | 63.38  | 0.429  |
| 124   | perplexity, kl_divergence, gini     | 33.62  | 63.33  | 0.429  |
| 24    | kl_divergence, gini                 | 33.56  | 63.34  | 0.428  |
| 4     | gini                                | 33.51  | 63.22  | 0.434  |
| 12    | perplexity, kl_divergence           | 33.47  | 63.19  | 0.428  |
| 123   | perplexity, kl_divergence, entropy  | 33.48  | 63.17  | 0.426  |
| 1     | perplexity                          | 33.33  | 63.11  | 0.438  |

#### **Metric-by-metric bests:**
- **Highest BLEU:** 33.73 (`3`)
- **Highest ChrF++:** 63.51 (`14`)
- **Highest COMET:** 0.438 (`1`)

---

### **Analysis**

- **Key 3** (`entropy`) has the **highest BLEU**, but its ChrF++ and COMET are not the highest.
- **Key 14** (`perplexity, gini`) has the **highest ChrF++**, and its BLEU and COMET are both very high.
- **Key 1** (`perplexity`) has the **highest COMET**, but its BLEU and ChrF++ are lower than Key 14 and Key 3.
- **Key 13** (`perplexity, entropy`) and **Key 124** (`perplexity, kl_divergence, gini`) are also strong, but not the best in any single metric.

---

### **Conclusion**

- **Key 14** (`perplexity, gini`) is the **most balanced**:
  - **BLEU:** 33.69 (second best, only 0.04 below the highest)
  - **ChrF++:** 63.51 (**best**)
  - **COMET:** 0.430 (third best, only 0.008 below the highest)

- **Key 1** (`perplexity`) is best for COMET, but lags in BLEU and ChrF++.
- **Key 3** (`entropy`) is best for BLEU, but lags in ChrF++ and COMET.

---

## **Final Recommendation**

> **The best overall metric combination for it2en is: `perplexity, gini` (Key 14).**
>
> It achieves the highest ChrF++, nearly the highest BLEU, and a very high COMET, making it the most balanced and robust choice for this direction.