# Translation Evaluation Results

## en2de | Qwen2.5-14B-Instruct | metric: kl_divergence | key: 2
- **Avg BLEU**: 22.11
- **Avg ChrF++**: 53.92
- **Avg COMET**: 0.414

## en2de | Qwen2.5-14B-Instruct | metric: kl_divergence, gini | key: 24
- **Avg BLEU**: 22.64
- **Avg ChrF++**: 54.15
- **Avg COMET**: 0.417

## en2de | Qwen2.5-14B-Instruct | metric: perplexity, kl_divergence, gini | key: 124
- **Avg BLEU**: 22.28
- **Avg ChrF++**: 53.76
- **Avg COMET**: 0.416

## en2de | Qwen2.5-14B-Instruct | metric: kl_divergence, entropy | key: 23
- **Avg BLEU**: 21.96
- **Avg ChrF++**: 53.52
- **Avg COMET**: 0.412

## en2de | Qwen2.5-14B-Instruct | metric: entropy | key: 3
- **Avg BLEU**: 22.06
- **Avg ChrF++**: 53.14
- **Avg COMET**: 0.419

## en2de | Qwen2.5-14B-Instruct | metric: perplexity, entropy, gini | key: 134
- **Avg BLEU**: 22.06
- **Avg ChrF++**: 53.27
- **Avg COMET**: 0.411

## en2de | Qwen2.5-14B-Instruct | metric: perplexity | key: 1
- **Avg BLEU**: 22.44
- **Avg ChrF++**: 53.84
- **Avg COMET**: 0.421

## en2de | Qwen2.5-14B-Instruct | metric: perplexity, kl_divergence | key: 12
- **Avg BLEU**: 22.39
- **Avg ChrF++**: 54.01
- **Avg COMET**: 0.415

## en2de | Qwen2.5-14B-Instruct | metric: kl_divergence, entropy, gini | key: 234
- **Avg BLEU**: 22.31
- **Avg ChrF++**: 53.47
- **Avg COMET**: 0.422

## en2de | Qwen2.5-14B-Instruct | metric: perplexity, kl_divergence, entropy, gini | key: 1234
- **Avg BLEU**: 22.35
- **Avg ChrF++**: 53.80
- **Avg COMET**: 0.417

## en2de | Qwen2.5-14B-Instruct | metric: perplexity, kl_divergence, entropy | key: 123
- **Avg BLEU**: 22.12
- **Avg ChrF++**: 53.43
- **Avg COMET**: 0.414

## en2de | Qwen2.5-14B-Instruct | metric: perplexity, entropy | key: 13
- **Avg BLEU**: 21.92
- **Avg ChrF++**: 53.15
- **Avg COMET**: 0.420

## en2de | Qwen2.5-14B-Instruct | metric: gini | key: 4
- **Avg BLEU**: 22.75
- **Avg ChrF++**: 54.46
- **Avg COMET**: 0.418

## en2de | Qwen2.5-14B-Instruct | metric: entropy, gini | key: 34
- **Avg BLEU**: 22.23
- **Avg ChrF++**: 53.49
- **Avg COMET**: 0.414

## en2de | Qwen2.5-14B-Instruct | metric: perplexity, gini | key: 14
- **Avg BLEU**: 22.25
- **Avg ChrF++**: 53.64
- **Avg COMET**: 0.414



---
---

### **Top Scores by Metric**

| Key   | Metrics Used                        | BLEU   | ChrF++ | COMET  |
|-------|-------------------------------------|--------|--------|--------|
| 4     | gini                                | 22.75  | 54.46  | 0.418  |
| 24    | kl_divergence, gini                 | 22.64  | 54.15  | 0.417  |
| 1     | perplexity                          | 22.44  | 53.84  | 0.421  |
| 12    | perplexity, kl_divergence           | 22.39  | 54.01  | 0.415  |
| 1234  | perplexity, kl_divergence, entropy, gini | 22.35 | 53.80 | 0.417  |
| 234   | kl_divergence, entropy, gini        | 22.31  | 53.47  | 0.422  |
| 124   | perplexity, kl_divergence, gini     | 22.28  | 53.76  | 0.416  |

#### **Metric-by-metric bests:**
- **Highest BLEU:** 22.75 (`4`)
- **Highest ChrF++:** 54.46 (`4`)
- **Highest COMET:** 0.422 (`234`)

---

### **Analysis**

- **Key 4** (`gini`) has the **highest BLEU** and **highest ChrF++**, and its COMET (0.418) is among the top.
- **Key 234** (`kl_divergence, entropy, gini`) has the **highest COMET** (0.422), but its BLEU (22.31) and ChrF++ (53.47) are lower than Key 4.
- **Key 24** (`kl_divergence, gini`) is also strong across all metrics, but slightly lower than Key 4.
- **Key 1** (`perplexity`) has the **second highest COMET** (0.421), but lower BLEU and ChrF++ than Key 4.

---

### **Conclusion**

- **Key 4** (`gini`) is the **overall best**:  
  - **BLEU:** 22.75 (**best**)
  - **ChrF++:** 54.46 (**best**)
  - **COMET:** 0.418 (**top 3**)

- **Key 234** (`kl_divergence, entropy, gini`) is best if you only care about COMET, but it lags in BLEU and ChrF++.

---

## **Final Recommendation**

> **The best overall metric combination for en2de is: `gini` (Key 4).**
>
> It achieves the highest BLEU and ChrF++ and is among the top for COMET, making it the most balanced and robust choice for this direction.