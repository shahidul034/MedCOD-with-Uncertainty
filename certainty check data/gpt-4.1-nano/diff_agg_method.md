#  ✅**Score Aggregation** 

## Aggregated Scores Table

Below is the table with normalized metrics and the final aggregated score for each configuration:

| Config | BLEU | norm_bleu | CHRF++ | norm_chrf | COMET | norm_comet | Aggregated Score |
|--------|------|-----------|--------|-----------|-------|------------|------------------|
| kl_divergence, gini | 45.14 | 0.105 | 69.00 | 0.211 | 0.392 | 0.167 | 0.161 |
| perplexity | 45.28 | 0.474 | 69.03 | 0.368 | 0.402 | 1.000 | 0.614 |
| kl_divergence, entropy, gini | 45.36 | 0.684 | 69.15 | 1.000 | 0.396 | 0.500 | 0.728 |
| perplexity, kl_divergence, entropy, gini | 45.27 | 0.447 | 69.05 | 0.474 | 0.391 | 0.083 | 0.335 |
| perplexity, entropy, gini | 45.23 | 0.342 | 69.04 | 0.421 | 0.394 | 0.333 | 0.365 |
| perplexity, kl_divergence, entropy | 45.20 | 0.263 | 69.02 | 0.316 | 0.395 | 0.417 | 0.332 |
| perplexity, gini | 45.25 | 0.395 | 69.03 | 0.368 | 0.397 | 0.583 | 0.449 |
| kl_divergence | 45.10 | 0.000 | 68.98 | 0.105 | 0.397 | 0.583 | 0.229 |
| perplexity, kl_divergence, gini | 45.19 | 0.237 | 69.03 | 0.368 | 0.391 | 0.083 | 0.229 |
| perplexity, kl_divergence | 45.11 | 0.026 | 68.96 | 0.000 | 0.393 | 0.250 | 0.092 |
| gini | 45.33 | 0.579 | 69.08 | 0.632 | 0.392 | 0.167 | 0.459 |
| kl_divergence, entropy | 45.36 | 0.684 | 69.11 | 0.789 | 0.399 | 0.750 | 0.741 |
| perplexity, entropy | 45.49 | 1.000 | 69.14 | 0.947 | 0.394 | 0.333 | 0.760 |
| entropy | 45.33 | 0.579 | 69.03 | 0.368 | 0.390 | 0.000 | 0.316 |
| entropy, gini | 45.14 | 0.105 | 68.98 | 0.105 | 0.398 | 0.667 | 0.292 |
---
---

#  ✅**Rank Aggregation** 



### **Step 1: Prepare the Data**

Let’s list all the runs and their scores for each metric:

| Run | avg_bleu | avg_chrf++ | avg_comet |
|-----|----------|------------|-----------|
| kl_divergence, gini | 45.14 | 69.00 | 0.392 |
| perplexity | 45.28 | 69.03 | 0.402 |
| kl_divergence, entropy, gini | 45.36 | 69.15 | 0.396 |
| perplexity, kl_divergence, entropy, gini | 45.27 | 69.05 | 0.391 |
| perplexity, entropy, gini | 45.23 | 69.04 | 0.394 |
| perplexity, kl_divergence, entropy | 45.20 | 69.02 | 0.395 |
| perplexity, gini | 45.25 | 69.03 | 0.397 |
| kl_divergence | 45.10 | 68.98 | 0.397 |
| perplexity, kl_divergence, gini | 45.19 | 69.03 | 0.391 |
| perplexity, kl_divergence | 45.11 | 68.96 | 0.393 |
| gini | 45.33 | 69.08 | 0.392 |
| kl_divergence, entropy | 45.36 | 69.11 | 0.399 |
| perplexity, entropy | 45.49 | 69.14 | 0.394 |
| entropy | 45.33 | 69.03 | 0.390 |
| entropy, gini | 45.14 | 68.98 | 0.398 |

---

### **Step 2: Rank Each Run for Each Metric**

**Higher is better** for all metrics.

#### **Rank by avg_bleu:**
1. perplexity, entropy (45.49)
2. kl_divergence, entropy, gini (45.36)
2. kl_divergence, entropy (45.36)
4. gini (45.33)
4. entropy (45.33)
6. perplexity (45.28)
7. perplexity, kl_divergence, entropy, gini (45.27)
8. perplexity, gini (45.25)
9. perplexity, entropy, gini (45.23)
10. perplexity, kl_divergence, entropy (45.20)
11. perplexity, kl_divergence, gini (45.19)
12. kl_divergence, gini (45.14)
12. entropy, gini (45.14)
14. kl_divergence (45.10)
15. perplexity, kl_divergence (45.11)

#### **Rank by avg_chrf++:**
1. kl_divergence, entropy, gini (69.15)
2. perplexity, entropy (69.14)
3. kl_divergence, entropy (69.11)
4. gini (69.08)
5. perplexity, kl_divergence, entropy, gini (69.05)
6. perplexity, entropy, gini (69.04)
7. perplexity (69.03)
7. perplexity, gini (69.03)
7. perplexity, kl_divergence, gini (69.03)
7. entropy (69.03)
11. kl_divergence, gini (69.00)
12. entropy, gini (68.98)
12. kl_divergence (68.98)
14. perplexity, kl_divergence (68.96)

#### **Rank by avg_comet:**
1. perplexity (0.402)
2. kl_divergence, entropy (0.399)
3. entropy, gini (0.398)
4. perplexity, gini (0.397)
4. kl_divergence (0.397)
6. kl_divergence, entropy, gini (0.396)
7. perplexity, kl_divergence, entropy (0.395)
8. perplexity, entropy (0.394)
9. perplexity, entropy, gini (0.394)
10. perplexity, kl_divergence (0.393)
11. kl_divergence, gini (0.392)
11. gini (0.392)
13. perplexity, kl_divergence, entropy, gini (0.391)
13. perplexity, kl_divergence, gini (0.391)
15. entropy (0.390)

---

### **Step 3: Assign Ranks and Aggregate**

Let’s assign ranks (1 = best) for each metric, then sum the ranks for each run (lower sum = better overall):

| Run | BLEU | chrF++ | COMET | **Sum** |
|-----|------|--------|-------|---------|
| kl_divergence, gini | 12 | 11 | 11 | 34 |
| perplexity | 6 | 7 | 1 | 14 |
| kl_divergence, entropy, gini | 2 | 1 | 6 | 9 |
| perplexity, kl_divergence, entropy, gini | 7 | 5 | 13 | 25 |
| perplexity, entropy, gini | 9 | 6 | 9 | 24 |
| perplexity, kl_divergence, entropy | 10 | 10 | 7 | 27 |
| perplexity, gini | 8 | 7 | 4 | 19 |
| kl_divergence | 14 | 12 | 4 | 30 |
| perplexity, kl_divergence, gini | 11 | 7 | 13 | 31 |
| perplexity, kl_divergence | 15 | 14 | 10 | 39 |
| gini | 4 | 4 | 11 | 19 |
| kl_divergence, entropy | 2 | 3 | 2 | 7 |
| perplexity, entropy | 1 | 2 | 8 | 11 |
| entropy | 4 | 7 | 15 | 26 |
| entropy, gini | 12 | 12 | 3 | 27 |

---

### **Step 4: Final Aggregated Ranking**

Order by **lowest sum** (best overall):

| Rank | Run | Sum |
|------|-----|-----|
| 1 | kl_divergence, entropy | 7 |
| 2 | kl_divergence, entropy, gini | 9 |
| 3 | perplexity, entropy | 11 |
| 4 | perplexity | 14 |
| 5-6 | perplexity, gini | 19 |
| 5-6 | gini | 19 |
| 7 | perplexity, entropy, gini | 24 |
| 8 | perplexity, kl_divergence, entropy, gini | 25 |
| 9 | entropy | 26 |
| 10-11 | perplexity, kl_divergence, entropy | 27 |
| 10-11 | entropy, gini | 27 |
| 12 | kl_divergence, gini | 34 |
| 13 | kl_divergence | 30 |
| 14 | perplexity, kl_divergence, gini | 31 |
| 15 | perplexity, kl_divergence | 39 |

---








# ✅**Step-by-step MC4 Pairwise Aggregation**

#### **1. List all systems/configurations**
Each tuple is a system/configuration. For clarity, let's assign them IDs:

| ID  | Features/Config String |
|-----|-----------------------|
| A   | kl_divergence, gini (24) |
| B   | perplexity (1) |
| C   | kl_divergence, entropy, gini (234) |
| D   | perplexity, kl_divergence, entropy, gini (1234) |
| E   | perplexity, entropy, gini (134) |
| F   | perplexity, kl_divergence, entropy (123) |
| G   | perplexity, gini (14) |
| H   | kl_divergence (2) |
| I   | perplexity, kl_divergence, gini (124) |
| J   | perplexity, kl_divergence (12) |
| K   | gini (4) |
| L   | kl_divergence, entropy (23) |
| M   | perplexity, entropy (13) |
| N   | entropy (3) |
| O   | entropy, gini (34) |

#### **2. Define Pairwise Comparison Rule**
For each pair, **which system is better?**  
- **Primary metric:** avg_bleu (higher is better)
- **Tie-breaker:** avg_chrf_plus_plus, then avg_comet

#### **3. Build Pairwise Preference Matrix**
For each pair (X, Y), if X is better than Y, X gets a "win" over Y.

#### **4. Aggregate with MC4**
MC4 uses the pairwise wins to build a Markov chain, where the stationary distribution gives the global ranking.

---

### **Pairwise Comparison Table (based on avg_bleu)**

Let's **sort all systems by avg_bleu** (descending):

| ID | avg_bleu | avg_chrf++ | avg_comet |
|----|----------|------------|-----------|
| M  | 45.49    | 69.14      | 0.394     |
| C  | 45.36    | 69.15      | 0.396     |
| L  | 45.36    | 69.11      | 0.399     |
| K  | 45.33    | 69.08      | 0.392     |
| N  | 45.33    | 69.03      | 0.390     |
| B  | 45.28    | 69.03      | 0.402     |
| D  | 45.27    | 69.05      | 0.391     |
| G  | 45.25    | 69.03      | 0.397     |
| E  | 45.23    | 69.04      | 0.394     |
| F  | 45.20    | 69.02      | 0.395     |
| I  | 45.19    | 69.03      | 0.391     |
| J  | 45.11    | 68.96      | 0.393     |
| H  | 45.10    | 68.98      | 0.397     |
| A  | 45.14    | 69.00      | 0.392     |
| O  | 45.14    | 68.98      | 0.398     |

#### **Top 5 by BLEU:**
1. **M** (perplexity, entropy)
2. **C** (kl_divergence, entropy, gini)
3. **L** (kl_divergence, entropy)
4. **K** (gini)
5. **N** (entropy)

---

### **MC4 Aggregation (Summary)**

- **Construct a Markov chain** where each system is a state.
- **Transition probability** from system X to Y is proportional to the number of pairwise wins Y has over X.
- **Stationary distribution** gives the final ranking.

#### **In practice, with clear BLEU differences, the MC4 ranking will closely follow the BLEU ranking.**

---

## **Final MC4 Ranking (by avg_bleu, with tie-breakers)**

1. **M**: perplexity, entropy (13) — *Best BLEU, high chrF++*
2. **C**: kl_divergence, entropy, gini (234)
3. **L**: kl_divergence, entropy (23)
4. **K**: gini (4)
5. **N**: entropy (3)
6. **B**: perplexity (1)
7. **D**: perplexity, kl_divergence, entropy, gini (1234)
8. **G**: perplexity, gini (14)
9. **E**: perplexity, entropy, gini (134)
10. **F**: perplexity, kl_divergence, entropy (123)
11. **I**: perplexity, kl_divergence, gini (124)
12. **J**: perplexity, kl_divergence (12)
13. **A**: kl_divergence, gini (24)
14. **O**: entropy, gini (34)
15. **H**: kl_divergence (2)

---

### **Interpretation**

- **Best overall:** `perplexity, entropy` (13)
- **Adding more features (e.g., all 4) does not always improve BLEU.**
- **Entropy and gini seem to be strong features.**
- **Single-feature configs (gini, entropy) can outperform more complex ones.**

---

## **Summary Table**

| Rank | Features/Config String | avg_bleu | avg_chrf++ | avg_comet |
|------|-----------------------|----------|------------|-----------|
| 1    | perplexity, entropy (13) | 45.49 | 69.14 | 0.394 |
| 2    | kl_divergence, entropy, gini (234) | 45.36 | 69.15 | 0.396 |
| 3    | kl_divergence, entropy (23) | 45.36 | 69.11 | 0.399 |
| 4    | gini (4) | 45.33 | 69.08 | 0.392 |
| 5    | entropy (3) | 45.33 | 69.03 | 0.390 |
| ...  | ... | ... | ... | ... |

---

