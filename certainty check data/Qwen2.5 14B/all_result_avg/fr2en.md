# Translation Evaluation Results

## fr2en | Qwen2.5-14B-Instruct | metric: kl_divergence | key: 2
- **Avg BLEU**: 46.28
- **Avg ChrF++**: 69.45
- **Avg COMET**: 0.399

## fr2en | Qwen2.5-14B-Instruct | metric: kl_divergence, gini | key: 24
- **Avg BLEU**: 46.61
- **Avg ChrF++**: 69.89
- **Avg COMET**: 0.398

## fr2en | Qwen2.5-14B-Instruct | metric: perplexity, kl_divergence, gini | key: 124
- **Avg BLEU**: 46.46
- **Avg ChrF++**: 69.84
- **Avg COMET**: 0.395

## fr2en | Qwen2.5-14B-Instruct | metric: kl_divergence, entropy | key: 23
- **Avg BLEU**: 46.92
- **Avg ChrF++**: 70.13
- **Avg COMET**: 0.400

## fr2en | Qwen2.5-14B-Instruct | metric: entropy | key: 3
- **Avg BLEU**: 46.46
- **Avg ChrF++**: 69.89
- **Avg COMET**: 0.397

## fr2en | Qwen2.5-14B-Instruct | metric: perplexity, entropy, gini | key: 134
- **Avg BLEU**: 46.69
- **Avg ChrF++**: 69.90
- **Avg COMET**: 0.396

## fr2en | Qwen2.5-14B-Instruct | metric: perplexity | key: 1
- **Avg BLEU**: 46.42
- **Avg ChrF++**: 69.83
- **Avg COMET**: 0.403

## fr2en | Qwen2.5-14B-Instruct | metric: perplexity, kl_divergence | key: 12
- **Avg BLEU**: 46.56
- **Avg ChrF++**: 69.87
- **Avg COMET**: 0.399

## fr2en | Qwen2.5-14B-Instruct | metric: kl_divergence, entropy, gini | key: 234
- **Avg BLEU**: 46.32
- **Avg ChrF++**: 69.77
- **Avg COMET**: 0.395

## fr2en | Qwen2.5-14B-Instruct | metric: perplexity, kl_divergence, entropy, gini | key: 1234
- **Avg BLEU**: 46.55
- **Avg ChrF++**: 69.90
- **Avg COMET**: 0.399

## fr2en | Qwen2.5-14B-Instruct | metric: perplexity, kl_divergence, entropy | key: 123
- **Avg BLEU**: 46.76
- **Avg ChrF++**: 69.94
- **Avg COMET**: 0.398

## fr2en | Qwen2.5-14B-Instruct | metric: perplexity, entropy | key: 13
- **Avg BLEU**: 46.75
- **Avg ChrF++**: 70.00
- **Avg COMET**: 0.396

## fr2en | Qwen2.5-14B-Instruct | metric: gini | key: 4
- **Avg BLEU**: 46.50
- **Avg ChrF++**: 69.71
- **Avg COMET**: 0.394

## fr2en | Qwen2.5-14B-Instruct | metric: entropy, gini | key: 34
- **Avg BLEU**: 46.63
- **Avg ChrF++**: 69.92
- **Avg COMET**: 0.396

## fr2en | Qwen2.5-14B-Instruct | metric: perplexity, gini | key: 14
- **Avg BLEU**: 46.49
- **Avg ChrF++**: 69.82
- **Avg COMET**: 0.392


---

---

### **Top Scores by Metric**

| Key   | Metrics Used                        | BLEU   | ChrF++ | COMET  |
|-------|-------------------------------------|--------|--------|--------|
| 23    | kl_divergence, entropy              | 46.92  | 70.13  | 0.400  |
| 123   | perplexity, kl_divergence, entropy  | 46.76  | 69.94  | 0.398  |
| 13    | perplexity, entropy                 | 46.75  | 70.00  | 0.396  |
| 134   | perplexity, entropy, gini           | 46.69  | 69.90  | 0.396  |
| 34    | entropy, gini                       | 46.63  | 69.92  | 0.396  |
| 24    | kl_divergence, gini                 | 46.61  | 69.89  | 0.398  |
| 12    | perplexity, kl_divergence           | 46.56  | 69.87  | 0.399  |
| 1234  | perplexity, kl_divergence, entropy, gini | 46.55 | 69.90 | 0.399  |
| 1     | perplexity                          | 46.42  | 69.83  | 0.403  |

#### **Metric-by-metric bests:**
- **Highest BLEU:** 46.92 (`23`)
- **Highest ChrF++:** 70.13 (`23`)
- **Highest COMET:** 0.403 (`1`)

---

### **Analysis**

- **Key 23** (`kl_divergence, entropy`) has the **highest BLEU** and **highest ChrF++**, and a very high COMET (0.400).
- **Key 1** (`perplexity`) has the **highest COMET** (0.403), but its BLEU and ChrF++ are lower than Key 23.
- **Key 123** (`perplexity, kl_divergence, entropy`) and **Key 13** (`perplexity, entropy`) are also strong, but not the best in any metric.

---

### **Conclusion**

- **Key 23** (`kl_divergence, entropy`) is the **overall best**:
  - **BLEU:** 46.92 (**best**)
  - **ChrF++:** 70.13 (**best**)
  - **COMET:** 0.400 (**very close to the best**)

- If you **prioritize COMET** above all, **Key 1** (`perplexity`) is best for COMET, but it lags in BLEU and ChrF++.

---

## **Final Recommendation**

> **The best overall metric combination for fr2en is: `kl_divergence, entropy` (Key 23).**
>
> It achieves the highest BLEU and ChrF++, and a very high COMET, making it the most balanced and robust choice for this direction.