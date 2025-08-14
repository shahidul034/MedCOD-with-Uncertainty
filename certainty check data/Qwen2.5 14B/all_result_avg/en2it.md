# Translation Evaluation Results

## en2it | Qwen2.5-14B-Instruct | metric: kl_divergence | key: 2
- **Avg BLEU**: 26.08
- **Avg ChrF++**: 56.57
- **Avg COMET**: 0.282

## en2it | Qwen2.5-14B-Instruct | metric: kl_divergence, gini | key: 24
- **Avg BLEU**: 26.01
- **Avg ChrF++**: 56.56
- **Avg COMET**: 0.287

## en2it | Qwen2.5-14B-Instruct | metric: perplexity, kl_divergence, gini | key: 124
- **Avg BLEU**: 26.37
- **Avg ChrF++**: 57.02
- **Avg COMET**: 0.274

## en2it | Qwen2.5-14B-Instruct | metric: kl_divergence, entropy | key: 23
- **Avg BLEU**: 26.17
- **Avg ChrF++**: 56.77
- **Avg COMET**: 0.284

## en2it | Qwen2.5-14B-Instruct | metric: entropy | key: 3
- **Avg BLEU**: 26.17
- **Avg ChrF++**: 56.63
- **Avg COMET**: 0.277

## en2it | Qwen2.5-14B-Instruct | metric: perplexity, entropy, gini | key: 134
- **Avg BLEU**: 26.23
- **Avg ChrF++**: 56.83
- **Avg COMET**: 0.277

## en2it | Qwen2.5-14B-Instruct | metric: perplexity | key: 1
- **Avg BLEU**: 26.26
- **Avg ChrF++**: 56.75
- **Avg COMET**: 0.275

## en2it | Qwen2.5-14B-Instruct | metric: perplexity, kl_divergence | key: 12
- **Avg BLEU**: 26.23
- **Avg ChrF++**: 56.68
- **Avg COMET**: 0.285

## en2it | Qwen2.5-14B-Instruct | metric: kl_divergence, entropy, gini | key: 234
- **Avg BLEU**: 26.25
- **Avg ChrF++**: 56.74
- **Avg COMET**: 0.284

## en2it | Qwen2.5-14B-Instruct | metric: perplexity, kl_divergence, entropy, gini | key: 1234
- **Avg BLEU**: 26.17
- **Avg ChrF++**: 56.62
- **Avg COMET**: 0.278

## en2it | Qwen2.5-14B-Instruct | metric: perplexity, kl_divergence, entropy | key: 123
- **Avg BLEU**: 26.57
- **Avg ChrF++**: 57.06
- **Avg COMET**: 0.278

## en2it | Qwen2.5-14B-Instruct | metric: perplexity, entropy | key: 13
- **Avg BLEU**: 26.25
- **Avg ChrF++**: 56.55
- **Avg COMET**: 0.285

## en2it | Qwen2.5-14B-Instruct | metric: gini | key: 4
- **Avg BLEU**: 26.34
- **Avg ChrF++**: 56.89
- **Avg COMET**: 0.278

## en2it | Qwen2.5-14B-Instruct | metric: entropy, gini | key: 34
- **Avg BLEU**: 25.95
- **Avg ChrF++**: 56.55
- **Avg COMET**: 0.284

## en2it | Qwen2.5-14B-Instruct | metric: perplexity, gini | key: 14
- **Avg BLEU**: 26.31
- **Avg ChrF++**: 56.68
- **Avg COMET**: 0.278


---
---

### **Top Scores by Metric**

| Key   | Metrics Used                        | BLEU   | ChrF++ | COMET  |
|-------|-------------------------------------|--------|--------|--------|
| 123   | perplexity, kl_divergence, entropy  | 26.57  | 57.06  | 0.278  |
| 124   | perplexity, kl_divergence, gini     | 26.37  | 57.02  | 0.274  |
| 4     | gini                                | 26.34  | 56.89  | 0.278  |
| 14    | perplexity, gini                    | 26.31  | 56.68  | 0.278  |
| 1     | perplexity                          | 26.26  | 56.75  | 0.275  |
| 234   | kl_divergence, entropy, gini        | 26.25  | 56.74  | 0.284  |
| 13    | perplexity, entropy                 | 26.25  | 56.55  | 0.285  |
| 12    | perplexity, kl_divergence           | 26.23  | 56.68  | 0.285  |
| 134   | perplexity, entropy, gini           | 26.23  | 56.83  | 0.277  |
| 2     | kl_divergence                       | 26.08  | 56.57  | 0.282  |

#### **Metric-by-metric bests:**
- **Highest BLEU:** 26.57 (`123`)
- **Highest ChrF++:** 57.06 (`123`)
- **Highest COMET:** 0.287 (`24`)

---

### **Analysis**

- **Key 123** (`perplexity, kl_divergence, entropy`) has the **highest BLEU** and **highest ChrF++**, but its COMET (0.278) is not the highest.
- **Key 24** (`kl_divergence, gini`) has the **highest COMET** (0.287), but its BLEU (26.01) and ChrF++ (56.56) are lower than Key 123.
- **Key 12** (`perplexity, kl_divergence`) and **Key 13** (`perplexity, entropy`) have the **second highest COMET** (0.285), and their BLEU and ChrF++ are also high, but not the highest.
- **Key 124** (`perplexity, kl_divergence, gini`) is very close to the top in BLEU and ChrF++, but has the lowest COMET among the top BLEU/ChrF++ scores.

---

### **Conclusion**

- **Key 123** (`perplexity, kl_divergence, entropy`) is the **overall best**:
  - **BLEU:** 26.57 (**best**)
  - **ChrF++:** 57.06 (**best**)
  - **COMET:** 0.278 (**good, but not the highest**)

- If you **prioritize COMET** above all, **Key 24** (`kl_divergence, gini`) is best for COMET, but it lags in BLEU and ChrF++.

---

## **Final Recommendation**

> **The best overall metric combination for en2it is: `perplexity, kl_divergence, entropy` (Key 123).**
>
> It achieves the highest BLEU and ChrF++, and a competitive COMET, making it the most balanced and robust choice for this direction.