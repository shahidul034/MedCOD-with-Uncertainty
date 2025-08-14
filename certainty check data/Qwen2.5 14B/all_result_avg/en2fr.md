# Translation Evaluation Results

## en2fr | Qwen2.5-14B-Instruct | metric: kl_divergence | key: 2
- **Avg BLEU**: 43.64
- **Avg ChrF++**: 68.51
- **Avg COMET**: 0.336

## en2fr | Qwen2.5-14B-Instruct | metric: kl_divergence, gini | key: 24
- **Avg BLEU**: 42.87
- **Avg ChrF++**: 68.15
- **Avg COMET**: 0.332

## en2fr | Qwen2.5-14B-Instruct | metric: perplexity, kl_divergence, gini | key: 124
- **Avg BLEU**: 43.02
- **Avg ChrF++**: 68.29
- **Avg COMET**: 0.332

## en2fr | Qwen2.5-14B-Instruct | metric: kl_divergence, entropy | key: 23
- **Avg BLEU**: 43.20
- **Avg ChrF++**: 68.35
- **Avg COMET**: 0.324

## en2fr | Qwen2.5-14B-Instruct | metric: entropy | key: 3
- **Avg BLEU**: 43.10
- **Avg ChrF++**: 68.23
- **Avg COMET**: 0.327

## en2fr | Qwen2.5-14B-Instruct | metric: perplexity, entropy, gini | key: 134
- **Avg BLEU**: 43.08
- **Avg ChrF++**: 68.21
- **Avg COMET**: 0.336

## en2fr | Qwen2.5-14B-Instruct | metric: perplexity | key: 1
- **Avg BLEU**: 42.92
- **Avg ChrF++**: 68.24
- **Avg COMET**: 0.331

## en2fr | Qwen2.5-14B-Instruct | metric: perplexity, kl_divergence | key: 12
- **Avg BLEU**: 43.45
- **Avg ChrF++**: 68.40
- **Avg COMET**: 0.332

## en2fr | Qwen2.5-14B-Instruct | metric: kl_divergence, entropy, gini | key: 234
- **Avg BLEU**: 43.35
- **Avg ChrF++**: 68.29
- **Avg COMET**: 0.330

## en2fr | Qwen2.5-14B-Instruct | metric: perplexity, kl_divergence, entropy, gini | key: 1234
- **Avg BLEU**: 42.79
- **Avg ChrF++**: 68.06
- **Avg COMET**: 0.328

## en2fr | Qwen2.5-14B-Instruct | metric: perplexity, kl_divergence, entropy | key: 123
- **Avg BLEU**: 43.03
- **Avg ChrF++**: 68.29
- **Avg COMET**: 0.325

## en2fr | Qwen2.5-14B-Instruct | metric: perplexity, entropy | key: 13
- **Avg BLEU**: 43.40
- **Avg ChrF++**: 68.42
- **Avg COMET**: 0.334

## en2fr | Qwen2.5-14B-Instruct | metric: gini | key: 4
- **Avg BLEU**: 43.02
- **Avg ChrF++**: 68.25
- **Avg COMET**: 0.334

## en2fr | Qwen2.5-14B-Instruct | metric: entropy, gini | key: 34
- **Avg BLEU**: 43.58
- **Avg ChrF++**: 68.54
- **Avg COMET**: 0.332

## en2fr | Qwen2.5-14B-Instruct | metric: perplexity, gini | key: 14
- **Avg BLEU**: 43.23
- **Avg ChrF++**: 68.23
- **Avg COMET**: 0.333



---
---

### **Top Scores by Metric**

| Key   | Metrics Used                        | BLEU   | ChrF++ | COMET  |
|-------|-------------------------------------|--------|--------|--------|
| 2     | kl_divergence                       | 43.64  | 68.51  | 0.336  |
| 34    | entropy, gini                       | 43.58  | 68.54  | 0.332  |
| 12    | perplexity, kl_divergence           | 43.45  | 68.40  | 0.332  |
| 13    | perplexity, entropy                 | 43.40  | 68.42  | 0.334  |
| 234   | kl_divergence, entropy, gini        | 43.35  | 68.29  | 0.330  |
| 14    | perplexity, gini                    | 43.23  | 68.23  | 0.333  |
| 23    | kl_divergence, entropy              | 43.20  | 68.35  | 0.324  |
| 134   | perplexity, entropy, gini           | 43.08  | 68.21  | 0.336  |

#### **Metric-by-metric bests:**
- **Highest BLEU:** 43.64 (`2`)
- **Highest ChrF++:** 68.54 (`34`)
- **Highest COMET:** 0.336 (`2` and `134`)

---

### **Analysis**

- **Key 2** (`kl_divergence`) has the **highest BLEU**, **second highest ChrF++**, and **tied for highest COMET**.
- **Key 34** (`entropy, gini`) has the **highest ChrF++**, **second highest BLEU**, but slightly lower COMET.
- **Key 13** (`perplexity, entropy`) and **Key 14** (`perplexity, gini`) are also strong, but not the best in any metric.
- **Key 134** (`perplexity, entropy, gini`) is tied for highest COMET, but lower BLEU and ChrF++ than Key 2.

---

### **Conclusion**

- **Key 2** (`kl_divergence`) is the **overall best**:
  - **BLEU:** 43.64 (**best**)
  - **ChrF++:** 68.51 (**second best, only 0.03 below the highest**)
  - **COMET:** 0.336 (**tied for best**)

---

## **Final Recommendation**

> **The best overall metric combination for en2fr is: `kl_divergence` (Key 2).**
>
> It achieves the highest BLEU, nearly the highest ChrF++, and the highest COMET, making it the most balanced and robust choice for this direction.