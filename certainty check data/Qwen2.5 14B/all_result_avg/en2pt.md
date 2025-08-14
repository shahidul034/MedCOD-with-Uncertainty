# Translation Evaluation Results

## en2pt | Qwen2.5-14B-Instruct | metric: kl_divergence | key: 2
- **Avg BLEU**: 44.92
- **Avg ChrF++**: 70.28
- **Avg COMET**: 0.406

## en2pt | Qwen2.5-14B-Instruct | metric: kl_divergence, gini | key: 24
- **Avg BLEU**: 44.59
- **Avg ChrF++**: 70.11
- **Avg COMET**: 0.399

## en2pt | Qwen2.5-14B-Instruct | metric: perplexity, kl_divergence, gini | key: 124
- **Avg BLEU**: 44.62
- **Avg ChrF++**: 70.10
- **Avg COMET**: 0.398

## en2pt | Qwen2.5-14B-Instruct | metric: kl_divergence, entropy | key: 23
- **Avg BLEU**: 44.83
- **Avg ChrF++**: 70.18
- **Avg COMET**: 0.404

## en2pt | Qwen2.5-14B-Instruct | metric: entropy | key: 3
- **Avg BLEU**: 44.65
- **Avg ChrF++**: 70.00
- **Avg COMET**: 0.405

## en2pt | Qwen2.5-14B-Instruct | metric: perplexity, entropy, gini | key: 134
- **Avg BLEU**: 44.72
- **Avg ChrF++**: 70.15
- **Avg COMET**: 0.396

## en2pt | Qwen2.5-14B-Instruct | metric: perplexity | key: 1
- **Avg BLEU**: 45.05
- **Avg ChrF++**: 70.26
- **Avg COMET**: 0.406

## en2pt | Qwen2.5-14B-Instruct | metric: perplexity, kl_divergence | key: 12
- **Avg BLEU**: 44.77
- **Avg ChrF++**: 70.19
- **Avg COMET**: 0.409

## en2pt | Qwen2.5-14B-Instruct | metric: kl_divergence, entropy, gini | key: 234
- **Avg BLEU**: 44.46
- **Avg ChrF++**: 69.91
- **Avg COMET**: 0.400

## en2pt | Qwen2.5-14B-Instruct | metric: perplexity, kl_divergence, entropy, gini | key: 1234
- **Avg BLEU**: 44.61
- **Avg ChrF++**: 69.98
- **Avg COMET**: 0.402

## en2pt | Qwen2.5-14B-Instruct | metric: perplexity, kl_divergence, entropy | key: 123
- **Avg BLEU**: 44.47
- **Avg ChrF++**: 69.96
- **Avg COMET**: 0.397

## en2pt | Qwen2.5-14B-Instruct | metric: perplexity, entropy | key: 13
- **Avg BLEU**: 44.52
- **Avg ChrF++**: 69.78
- **Avg COMET**: 0.404

## en2pt | Qwen2.5-14B-Instruct | metric: gini | key: 4
- **Avg BLEU**: 44.18
- **Avg ChrF++**: 69.85
- **Avg COMET**: 0.400

## en2pt | Qwen2.5-14B-Instruct | metric: entropy, gini | key: 34
- **Avg BLEU**: 44.31
- **Avg ChrF++**: 69.95
- **Avg COMET**: 0.399

## en2pt | Qwen2.5-14B-Instruct | metric: perplexity, gini | key: 14
- **Avg BLEU**: 44.61
- **Avg ChrF++**: 69.99
- **Avg COMET**: 0.399


---

---

### **Top Scores by Metric**

| Key   | Metrics Used                        | BLEU   | ChrF++ | COMET  |
|-------|-------------------------------------|--------|--------|--------|
| 1     | perplexity                          | 45.05  | 70.26  | 0.406  |
| 2     | kl_divergence                       | 44.92  | 70.28  | 0.406  |
| 23    | kl_divergence, entropy              | 44.83  | 70.18  | 0.404  |
| 12    | perplexity, kl_divergence           | 44.77  | 70.19  | 0.409  |
| 134   | perplexity, entropy, gini           | 44.72  | 70.15  | 0.396  |
| 3     | entropy                             | 44.65  | 70.00  | 0.405  |
| 124   | perplexity, kl_divergence, gini     | 44.62  | 70.10  | 0.398  |
| 14    | perplexity, gini                    | 44.61  | 69.99  | 0.399  |
| 1234  | perplexity, kl_divergence, entropy, gini | 44.61 | 69.98 | 0.402  |

#### **Metric-by-metric bests:**
- **Highest BLEU:** 45.05 (`1`)
- **Highest ChrF++:** 70.28 (`2`)
- **Highest COMET:** 0.409 (`12`)

---

### **Analysis**

- **Key 1** (`perplexity`) has the **highest BLEU** and is tied for the **second highest COMET** (0.406), and its ChrF++ (70.26) is just 0.02 below the highest.
- **Key 2** (`kl_divergence`) has the **highest ChrF++** and is tied for the **second highest COMET** (0.406), and its BLEU (44.92) is just 0.13 below the highest.
- **Key 12** (`perplexity, kl_divergence`) has the **highest COMET** (0.409), and its BLEU (44.77) and ChrF++ (70.19) are both very high, though not the absolute highest.

---

### **Conclusion**

- **Key 1** (`perplexity`) is the **overall best**:
  - **BLEU:** 45.05 (**best**)
  - **ChrF++:** 70.26 (**second best, only 0.02 below the highest**)
  - **COMET:** 0.406 (**tied for second best, only 0.003 below the highest**)

- **Key 2** (`kl_divergence`) is also excellent, with the highest ChrF++ and tied for second best in COMET, but slightly lower BLEU.
- **Key 12** (`perplexity, kl_divergence`) is best if you **prioritize COMET**, but its BLEU and ChrF++ are slightly lower than Key 1 and Key 2.

---

## **Final Recommendation**

> **The best overall metric combination for en2pt is: `perplexity` (Key 1).**
>
> It achieves the highest BLEU, nearly the highest ChrF++, and is tied for the second highest COMET, making it the most balanced and robust choice for this direction.