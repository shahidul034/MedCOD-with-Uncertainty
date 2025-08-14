# Translation Evaluation Results

## es2en | Qwen2.5-14B-Instruct | metric: kl_divergence | key: 2
- **Avg BLEU**: 47.74
- **Avg ChrF++**: 72.75
- **Avg COMET**: 0.361

## es2en | Qwen2.5-14B-Instruct | metric: kl_divergence, gini | key: 24
- **Avg BLEU**: 47.69
- **Avg ChrF++**: 72.75
- **Avg COMET**: 0.367

## es2en | Qwen2.5-14B-Instruct | metric: perplexity, kl_divergence, gini | key: 124
- **Avg BLEU**: 47.89
- **Avg ChrF++**: 72.79
- **Avg COMET**: 0.366

## es2en | Qwen2.5-14B-Instruct | metric: kl_divergence, entropy | key: 23
- **Avg BLEU**: 48.10
- **Avg ChrF++**: 72.89
- **Avg COMET**: 0.362

## es2en | Qwen2.5-14B-Instruct | metric: entropy | key: 3
- **Avg BLEU**: 47.95
- **Avg ChrF++**: 73.01
- **Avg COMET**: 0.362

## es2en | Qwen2.5-14B-Instruct | metric: perplexity, entropy, gini | key: 134
- **Avg BLEU**: 47.74
- **Avg ChrF++**: 72.71
- **Avg COMET**: 0.355

## es2en | Qwen2.5-14B-Instruct | metric: perplexity | key: 1
- **Avg BLEU**: 47.94
- **Avg ChrF++**: 72.94
- **Avg COMET**: 0.365

## es2en | Qwen2.5-14B-Instruct | metric: perplexity, kl_divergence | key: 12
- **Avg BLEU**: 47.95
- **Avg ChrF++**: 72.82
- **Avg COMET**: 0.368

## es2en | Qwen2.5-14B-Instruct | metric: kl_divergence, entropy, gini | key: 234
- **Avg BLEU**: 47.76
- **Avg ChrF++**: 72.69
- **Avg COMET**: 0.362

## es2en | Qwen2.5-14B-Instruct | metric: perplexity, kl_divergence, entropy, gini | key: 1234
- **Avg BLEU**: 48.05
- **Avg ChrF++**: 73.00
- **Avg COMET**: 0.365

## es2en | Qwen2.5-14B-Instruct | metric: perplexity, kl_divergence, entropy | key: 123
- **Avg BLEU**: 47.64
- **Avg ChrF++**: 72.61
- **Avg COMET**: 0.367

## es2en | Qwen2.5-14B-Instruct | metric: perplexity, entropy | key: 13
- **Avg BLEU**: 47.82
- **Avg ChrF++**: 72.79
- **Avg COMET**: 0.367

## es2en | Qwen2.5-14B-Instruct | metric: gini | key: 4
- **Avg BLEU**: 47.83
- **Avg ChrF++**: 72.90
- **Avg COMET**: 0.359

## es2en | Qwen2.5-14B-Instruct | metric: entropy, gini | key: 34
- **Avg BLEU**: 47.88
- **Avg ChrF++**: 72.80
- **Avg COMET**: 0.365

## es2en | Qwen2.5-14B-Instruct | metric: perplexity, gini | key: 14
- **Avg BLEU**: 48.04
- **Avg ChrF++**: 73.09
- **Avg COMET**: 0.364


---

---

### **Top Scores by Metric**

| Key   | Metrics Used                        | BLEU   | ChrF++ | COMET  |
|-------|-------------------------------------|--------|--------|--------|
| 23    | kl_divergence, entropy              | 48.10  | 72.89  | 0.362  |
| 1234  | perplexity, kl_divergence, entropy, gini | 48.05 | 73.00 | 0.365  |
| 14    | perplexity, gini                    | 48.04  | 73.09  | 0.364  |
| 124   | perplexity, kl_divergence, gini     | 47.89  | 72.79  | 0.366  |
| 3     | entropy                             | 47.95  | 73.01  | 0.362  |
| 12    | perplexity, kl_divergence           | 47.95  | 72.82  | 0.368  |
| 24    | kl_divergence, gini                 | 47.69  | 72.75  | 0.367  |
| 13    | perplexity, entropy                 | 47.82  | 72.79  | 0.367  |

#### **Metric-by-metric bests:**
- **Highest BLEU:** 48.10 (`23`)
- **Highest ChrF++:** 73.09 (`14`)
- **Highest COMET:** 0.368 (`12`)

---

### **Analysis**

- **Key 23** (`kl_divergence, entropy`) has the **highest BLEU** and very high ChrF++ and COMET.
- **Key 14** (`perplexity, gini`) has the **highest ChrF++**, and its BLEU and COMET are both very high.
- **Key 12** (`perplexity, kl_divergence`) has the **highest COMET**, and its BLEU and ChrF++ are also very high.
- **Key 1234** (`perplexity, kl_divergence, entropy, gini`) is extremely balanced, with all three metrics near the top.

---

### **Conclusion**

- **Key 23** (`kl_divergence, entropy`) is best for BLEU, but its COMET is a bit lower than the top.
- **Key 14** (`perplexity, gini`) is best for ChrF++, and its BLEU and COMET are both very close to the best.
- **Key 12** (`perplexity, kl_divergence`) is best for COMET, and its BLEU and ChrF++ are also very high.
- **Key 1234** (`perplexity, kl_divergence, entropy, gini`) is the most **balanced**:  
  - **BLEU:** 48.05 (second best, only 0.05 below the highest)
  - **ChrF++:** 73.00 (second best, only 0.09 below the highest)
  - **COMET:** 0.365 (third best, only 0.003 below the highest)

---

## **Final Recommendation**

> **The best overall metric combination for es2en is: `perplexity, kl_divergence, entropy, gini` (Key 1234).**
>
> It is the most balanced, with all three metrics near the top, making it the most robust choice for this direction. If you want the absolute best in a single metric, pick Key 23 (BLEU), Key 14 (ChrF++), or Key 12 (COMET), but for overall performance, Key 1234 is best.