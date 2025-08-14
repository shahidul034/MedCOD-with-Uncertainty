# Translation Evaluation Results

## en2ru | Qwen2.5-14B-Instruct | metric: kl_divergence | key: 2
- **Avg BLEU**: 28.03
- **Avg ChrF++**: 58.68
- **Avg COMET**: 0.413

## en2ru | Qwen2.5-14B-Instruct | metric: kl_divergence, gini | key: 24
- **Avg BLEU**: 27.88
- **Avg ChrF++**: 58.19
- **Avg COMET**: 0.407

## en2ru | Qwen2.5-14B-Instruct | metric: perplexity, kl_divergence, gini | key: 124
- **Avg BLEU**: 28.02
- **Avg ChrF++**: 58.58
- **Avg COMET**: 0.404

## en2ru | Qwen2.5-14B-Instruct | metric: kl_divergence, entropy | key: 23
- **Avg BLEU**: 28.10
- **Avg ChrF++**: 58.45
- **Avg COMET**: 0.404

## en2ru | Qwen2.5-14B-Instruct | metric: entropy | key: 3
- **Avg BLEU**: 27.89
- **Avg ChrF++**: 58.46
- **Avg COMET**: 0.410

## en2ru | Qwen2.5-14B-Instruct | metric: perplexity, entropy, gini | key: 134
- **Avg BLEU**: 27.41
- **Avg ChrF++**: 58.08
- **Avg COMET**: 0.413

## en2ru | Qwen2.5-14B-Instruct | metric: perplexity | key: 1
- **Avg BLEU**: 27.84
- **Avg ChrF++**: 58.55
- **Avg COMET**: 0.407

## en2ru | Qwen2.5-14B-Instruct | metric: perplexity, kl_divergence | key: 12
- **Avg BLEU**: 28.33
- **Avg ChrF++**: 58.81
- **Avg COMET**: 0.416

## en2ru | Qwen2.5-14B-Instruct | metric: kl_divergence, entropy, gini | key: 234
- **Avg BLEU**: 27.89
- **Avg ChrF++**: 58.40
- **Avg COMET**: 0.403

## en2ru | Qwen2.5-14B-Instruct | metric: perplexity, kl_divergence, entropy, gini | key: 1234
- **Avg BLEU**: 28.01
- **Avg ChrF++**: 58.62
- **Avg COMET**: 0.402

## en2ru | Qwen2.5-14B-Instruct | metric: perplexity, kl_divergence, entropy | key: 123
- **Avg BLEU**: 27.88
- **Avg ChrF++**: 58.08
- **Avg COMET**: 0.403

## en2ru | Qwen2.5-14B-Instruct | metric: perplexity, entropy | key: 13
- **Avg BLEU**: 27.89
- **Avg ChrF++**: 58.39
- **Avg COMET**: 0.415

## en2ru | Qwen2.5-14B-Instruct | metric: gini | key: 4
- **Avg BLEU**: 27.74
- **Avg ChrF++**: 58.34
- **Avg COMET**: 0.400

## en2ru | Qwen2.5-14B-Instruct | metric: entropy, gini | key: 34
- **Avg BLEU**: 27.84
- **Avg ChrF++**: 58.47
- **Avg COMET**: 0.413

## en2ru | Qwen2.5-14B-Instruct | metric: perplexity, gini | key: 14
- **Avg BLEU**: 27.44
- **Avg ChrF++**: 58.03
- **Avg COMET**: 0.402




---

### **Top Scores by Metric**

| Key   | Metrics Used                        | BLEU   | ChrF++ | COMET  |
|-------|-------------------------------------|--------|--------|--------|
| 12    | perplexity, kl_divergence           | 28.33  | 58.81  | 0.416  |
| 23    | kl_divergence, entropy              | 28.10  | 58.45  | 0.404  |
| 2     | kl_divergence                       | 28.03  | 58.68  | 0.413  |
| 1234  | perplexity, kl_divergence, entropy, gini | 28.01 | 58.62 | 0.402  |
| 124   | perplexity, kl_divergence, gini     | 28.02  | 58.58  | 0.404  |
| 3     | entropy                             | 27.89  | 58.46  | 0.410  |
| 13    | perplexity, entropy                 | 27.89  | 58.39  | 0.415  |
| 134   | perplexity, entropy, gini           | 27.41  | 58.08  | 0.413  |

#### **Metric-by-metric bests:**
- **Highest BLEU:** 28.33 (`12`)
- **Highest ChrF++:** 58.81 (`12`)
- **Highest COMET:** 0.416 (`12`)

---

### **Analysis**

- **Key 12** (`perplexity, kl_divergence`) has the **highest BLEU**, **highest ChrF++**, and **highest COMET**.
- **Key 2** (`kl_divergence`) is also strong, but slightly lower in all metrics compared to Key 12.
- **Key 13** (`perplexity, entropy`) has a high COMET (0.415), but lower BLEU and ChrF++ than Key 12.

---

### **Conclusion**

- **Key 12** (`perplexity, kl_divergence`) is the **overall best**:
  - **BLEU:** 28.33 (**best**)
  - **ChrF++:** 58.81 (**best**)
  - **COMET:** 0.416 (**best**)

---

## **Final Recommendation**

> **The best overall metric combination for en2ru is: `perplexity, kl_divergence` (Key 12).**
>
> It achieves the highest BLEU, highest ChrF++, and highest COMET, making it the most balanced and robust choice for this direction.