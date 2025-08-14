# Translation Evaluation Results

## en2es | Qwen2.5-14B-Instruct | metric: kl_divergence | key: 2
- **Avg BLEU**: 43.16
- **Avg ChrF++**: 67.11
- **Avg COMET**: 0.391

## en2es | Qwen2.5-14B-Instruct | metric: kl_divergence, gini | key: 24
- **Avg BLEU**: 42.43
- **Avg ChrF++**: 66.62
- **Avg COMET**: 0.393

## en2es | Qwen2.5-14B-Instruct | metric: perplexity, kl_divergence, gini | key: 124
- **Avg BLEU**: 42.52
- **Avg ChrF++**: 66.65
- **Avg COMET**: 0.390

## en2es | Qwen2.5-14B-Instruct | metric: kl_divergence, entropy | key: 23
- **Avg BLEU**: 42.96
- **Avg ChrF++**: 66.89
- **Avg COMET**: 0.392

## en2es | Qwen2.5-14B-Instruct | metric: entropy | key: 3
- **Avg BLEU**: 42.68
- **Avg ChrF++**: 66.71
- **Avg COMET**: 0.381

## en2es | Qwen2.5-14B-Instruct | metric: perplexity, entropy, gini | key: 134
- **Avg BLEU**: 42.72
- **Avg ChrF++**: 66.68
- **Avg COMET**: 0.389

## en2es | Qwen2.5-14B-Instruct | metric: perplexity | key: 1
- **Avg BLEU**: 42.67
- **Avg ChrF++**: 66.82
- **Avg COMET**: 0.387

## en2es | Qwen2.5-14B-Instruct | metric: perplexity, kl_divergence | key: 12
- **Avg BLEU**: 43.52
- **Avg ChrF++**: 67.29
- **Avg COMET**: 0.396

## en2es | Qwen2.5-14B-Instruct | metric: kl_divergence, entropy, gini | key: 234
- **Avg BLEU**: 42.66
- **Avg ChrF++**: 66.66
- **Avg COMET**: 0.389

## en2es | Qwen2.5-14B-Instruct | metric: perplexity, kl_divergence, entropy, gini | key: 1234
- **Avg BLEU**: 42.73
- **Avg ChrF++**: 66.70
- **Avg COMET**: 0.394

## en2es | Qwen2.5-14B-Instruct | metric: perplexity, kl_divergence, entropy | key: 123
- **Avg BLEU**: 42.81
- **Avg ChrF++**: 66.77
- **Avg COMET**: 0.391

## en2es | Qwen2.5-14B-Instruct | metric: perplexity, entropy | key: 13
- **Avg BLEU**: 42.44
- **Avg ChrF++**: 66.54
- **Avg COMET**: 0.391

## en2es | Qwen2.5-14B-Instruct | metric: gini | key: 4
- **Avg BLEU**: 42.55
- **Avg ChrF++**: 66.62
- **Avg COMET**: 0.388

## en2es | Qwen2.5-14B-Instruct | metric: entropy, gini | key: 34
- **Avg BLEU**: 42.66
- **Avg ChrF++**: 66.73
- **Avg COMET**: 0.390

## en2es | Qwen2.5-14B-Instruct | metric: perplexity, gini | key: 14
- **Avg BLEU**: 42.61
- **Avg ChrF++**: 66.66
- **Avg COMET**: 0.396


---

---

### **Top Scores by Metric**

| Key   | Metrics Used                        | BLEU   | ChrF++ | COMET  |
|-------|-------------------------------------|--------|--------|--------|
| 12    | perplexity, kl_divergence           | 43.52  | 67.29  | 0.396  |
| 2     | kl_divergence                       | 43.16  | 67.11  | 0.391  |
| 23    | kl_divergence, entropy              | 42.96  | 66.89  | 0.392  |
| 123   | perplexity, kl_divergence, entropy  | 42.81  | 66.77  | 0.391  |
| 1234  | perplexity, kl_divergence, entropy, gini | 42.73 | 66.70 | 0.394  |
| 24    | kl_divergence, gini                 | 42.43  | 66.62  | 0.393  |
| 14    | perplexity, gini                    | 42.61  | 66.66  | 0.396  |

#### **Metric-by-metric bests:**
- **Highest BLEU:** 43.52 (`12`)
- **Highest ChrF++:** 67.29 (`12`)
- **Highest COMET:** 0.396 (`12` and `14`)

---

### **Analysis**

- **Key 12** (`perplexity, kl_divergence`) has the **highest BLEU**, **highest ChrF++**, and is **tied for highest COMET**.
- **Key 14** (`perplexity, gini`) is tied for highest COMET, but its BLEU and ChrF++ are lower than Key 12.
- **Key 2** (`kl_divergence`) and **Key 23** (`kl_divergence, entropy`) are also strong, but not as high as Key 12 in any metric.

---

### **Conclusion**

- **Key 12** (`perplexity, kl_divergence`) is the **overall best**:
  - **BLEU:** 43.52 (**best**)
  - **ChrF++:** 67.29 (**best**)
  - **COMET:** 0.396 (**tied for best**)

---

## **Final Recommendation**

> **The best overall metric combination for en2es is: `perplexity, kl_divergence` (Key 12).**
>
> It achieves the highest BLEU, highest ChrF++, and is tied for the highest COMET, making it the most balanced and robust choice for this direction.