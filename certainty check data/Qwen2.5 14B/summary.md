Model name: Qwen2.5 14B

### **Best Metric Combination by Language Direction**

| Language Pair | Best Metric Combination (Key) | Metrics Used                                 | Why? (Summary)                                                                                   |
|---------------|------------------------------|----------------------------------------------|--------------------------------------------------------------------------------------------------|
| **de2en**     | 14                           | perplexity, gini                            | Highest or near-highest BLEU/ChrF++ and strong COMET; most balanced overall.                     |
| **en2de**     | 4                            | gini                                         | Highest BLEU and ChrF++, top-3 COMET; most balanced overall.                                     |
| **en2es**     | 12                           | perplexity, kl_divergence                    | Highest BLEU, ChrF++, and tied for highest COMET; best overall.                                  |
| **en2fr**     | 2                            | kl_divergence                                | Highest BLEU and COMET, second-best ChrF++; best overall.                                        |
| **en2it**     | 123                          | perplexity, kl_divergence, entropy           | Highest BLEU and ChrF++, competitive COMET; most balanced.                                       |
| **en2pt**     | 1                            | perplexity                                   | Highest BLEU, near-highest ChrF++, and top COMET; most balanced.                                 |
| **en2ru**     | 12                           | perplexity, kl_divergence                    | Highest BLEU, ChrF++, and COMET; best overall.                                                   |
| **es2en**     | 1234                         | perplexity, kl_divergence, entropy, gini     | Top-2 in all metrics; most balanced and robust.                                                  |
| **fr2en**     | 23                           | kl_divergence, entropy                       | Highest BLEU and ChrF++, very high COMET; best overall.                                          |
| **it2en**     | 14                           | perplexity, gini                             | Highest ChrF++, near-highest BLEU, very high COMET; most balanced.                               |
| **pt2en**     | 124                          | perplexity, kl_divergence, gini              | Highest BLEU and ChrF++, very high COMET; most balanced.                                         |
| **ru2en**     | 124                          | perplexity, kl_divergence, gini              | Highest COMET, top-3 BLEU/ChrF++; most balanced and robust.                                      |

---
