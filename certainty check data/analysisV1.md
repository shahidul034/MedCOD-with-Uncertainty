Combination Selection Across Languages

We analyze the uncertainty-metric combinations selected for keyword ranking across 48 model–language settings (Tables 1–4). While absolute translation quality varies by model, the composition of the preferred uncertainty signals shows consistent cross-model and cross-language patterns.

Key cross-model prevalence
- Overall selection frequency across all models (n=48 language–model settings; a setting may include multiple metrics):
  - Perplexity (1): 33/48
  - KL divergence (2): 28/48
  - Gini (4): 21/48
  - Entropy (3): 17/48
- On average, ≈2 metrics were used per setting, indicating that composite signals are often preferred over single metrics.

Model-specific tendencies
- gpt-4.1-nano (Table 1): Perplexity (1) anchors 9/12 selections. KL (2), entropy (3), and gini (4) are added selectively by language; Russian and French directions favor non-perplexity signals (e.g., 2,3 for en→ru; 2,3 for fr→en), while Portuguese into English uniquely prefers entropy (3) alone.
- MediPhi-Instruct_translation (Table 2): Strong preference for gini (4) (9/12) with KL (2) as the secondary signal (7/12). Single-metric choices appear for en→es (4) and en→fr (2). Into-English directions typically require richer combinations (e.g., 2,3,4 for es→en, it→en; 1,2,3,4 for ru→en).
- Phi-3.5-mini-instruct (Table 3): Perplexity-dominant (1 in 11/12). Gini (4) is rarely used (3/12). Russian directions are the main exception to single-metric reliance (2,3 for ru→en; 1,2,3 for en→ru).
- Qwen2.5-14B-instruct (Table 4): KL (2) is most frequent (9/12); perplexity (1) appears in 8/12. Single-metric selections are common (e.g., de→en: 2; en→fr: 2; fr→en/it→en/pt→en: 1), suggesting strong calibration where one signal suffices.

Language- and direction-specific patterns
- German
  - de→en: KL (2) is the most consistent choice across models (3/4 models include 2).
  - en→de: Perplexity (1) appears in 3/4 models; KL (2) appears in 2/4. Multi-metric combinations are common in non-GPT models.
- Romance languages (es, fr, it, pt)
  - en→es and en→pt: Perplexity (1) is a stable choice; for en→pt, 1 appears in all 4 models.
  - en→fr: Split between 1 and 2; no single dominant combination across models.
  - en→it: 1 and 4 each appear in 3/4 models; many models add an auxiliary signal to 1.
  - Into English (xx→en): For fr→en, 1 appears in 3/4 models; for it→en, both 1 and 2 appear in 3/4 models. pt→en is heterogeneous (1 and 4 each in 2/4).
- Russian
  - en→ru: KL (2) is common (3/4 models), often with 1 and/or 3.
  - ru→en: KL (2) is the only metric present in all 4 models; 1 and 4 appear in 3/4. This direction consistently favors composite signals in three models (GPT, MediPhi, Qwen).

Alignment with quality trends
- Languages with higher baseline similarity to English (es, pt) typically succeed with perplexity-centered selections (1 or 1+2), whereas morphologically richer or more distant pairs (de, ru) more frequently require KL (2) and, in some models, additional dispersion/inequality measures (3/4).
- Single-metric selections do not uniformly underperform: Qwen commonly succeeds with single 1 or 2; Phi often succeeds with single 1 into English. Conversely, MediPhi often benefits from including 4, especially out of English.

Practical guidance
- Default across languages: Use perplexity (1) as the backbone; it is the most portable signal.
- When to add KL (2):
  - German and Russian directions (both ways), and generally when moving out of English to non-Romance languages.
  - Qwen benefits from 1+2 for many en→xx and xx→en cases.
- When to add entropy (3):
  - Selectively for Russian and for cases where 1 alone under-ranks informative keywords (seen in GPT and Phi for en→ru; GPT for pt→en).
- When to add gini (4):
  - Particularly effective for MediPhi (dominant in 9/12); also a useful complement to 1 for GPT in some en→xx settings and to 2 for Qwen in ru→en.
- Directionality:
  - Into English often tolerates simpler selections for Romance languages (1 or 1+2).
  - Out of English or into morphologically complex languages tends to benefit from adding 2 and, for some models, 4.

Takeaways
- There is no single combination that dominates across all languages and models. However, perplexity (1) and KL divergence (2) are the most transferable building blocks.
- Model-specific calibration matters: MediPhi favors gini (4), Qwen leans on KL (2), Phi relies on perplexity (1), and GPT mixes 1 with auxiliary signals depending on language/direction.
- A language- and model-aware selection policy—starting from 1, then adding 2 (and 4 for MediPhi-like models) for Germanic/Slavic directions—provides robust coverage with minimal complexity.

---
---

Combination Selection Across Languages

Given the dual-prompt scoring (source→English and English→source) and prompt-averaged uncertainty estimates per keyword, we identify, for each model–language pair, the uncertainty-metric combination that yields the best downstream translation after top-k context selection. The “Metrics” column in the tables reflects the selected combination(s) per setting; the reported COMET, BLEU, and chrF++ are the resulting translation scores under that choice.

Global selection trends across all 48 settings
- Metric prevalence (counted by inclusion in the selected combination):
  - Perplexity (1): 33/48
  - KL divergence (2): 28/48
  - Negative entropy (3): 17/48
  - Gini (4): 21/48
- Combination size (number of metrics used in the selected combination):
  - 1 metric: 14/48
  - 2 metrics: 20/48
  - 3 metrics: 11/48
  - 4 metrics: 3/48
  - Average metrics per setting: 99/48 ≈ 2.06
Interpretation: two-signal combinations are the modal choice; single-metric selections succeed in a nontrivial minority of cases, while “use all four” is rarely optimal.

Model-specific preferences
- gpt-4.1-nano: Perplexity anchors most choices (1 in 9/12). KL (6/12) and Gini (6/12) augment 1 depending on direction; entropy appears selectively (5/12). Notable non-PPL selections include en→ru (2,3) and fr→en (2,3). One unique case uses entropy alone (pt→en: 3).
- MediPhi-Instruct_translation: Strong Gini preference (4 in 9/12), with KL as the secondary signal (2 in 7/12). Single-metric selections are common out of English (en→es: 4; en→fr: 2; en→ru: 4). The only all-four selection appears for ru→en (1,2,3,4).
- Phi-3.5-mini-instruct: Perplexity-dominant (1 in 11/12). KL and entropy appear as auxiliaries (each 6/12); Gini is rare (3/12). One all-four selection for en→es (1,2,3,4).
- Qwen2.5-14B-instruct: KL is most frequent (2 in 9/12), with perplexity also common (1 in 8/12). Single-metric selections are frequent (5/12), e.g., de→en: 2; en→fr: 2; fr→en/it→en/pt→en: 1. Typical winning patterns are 2 alone, 1 alone, or 1+2.

Language- and direction-specific patterns
- German
  - de→en: KL (2) is consistently useful (3/4 models include 2; Qwen selects 2 alone).
  - en→de: Perplexity (1) appears in 3/4 models; combinations often add 2/3/4 in non-GPT models, reflecting target-side morphology.
- Romance languages (es, fr, it, pt)
  - en→es and en→pt: Perplexity (1) is a stable backbone; for en→pt, 1 appears in all four models.
  - en→fr: Split between 1 and 2 (no single dominant signal).
  - en→it: Both 1 and 4 are common (each in 3/4 models); several models augment 1 with an auxiliary signal.
  - Into English: es→en and fr→en include 1 in 3/4 models; it→en includes both 1 and 2 in 3/4 models; pt→en is heterogeneous (1, 2, 3, 4 all appear across models), with GPT uniquely favoring 3 alone.
- Russian
  - en→ru: KL (2) is present in 3/4 models, often alongside 1 and/or 3; MediPhi is the exception, preferring 4 alone.
  - ru→en: KL (2) is universal (4/4). Three models select composites (GPT: 1,2,4; MediPhi: 1,2,3,4; Qwen: 1,2,4), while Phi relies on 2,3—underscoring the need for divergence- or dispersion-aware signals for Slavic→English.

Interaction with context size (top-k)
- Across models and languages, the best-performing combinations typically peak at smaller k (often k ∈ {1,2}), corroborating that uncertainty-guided pruning focuses the chain-of-dictionary on high-confidence anchors and avoids noise from low-confidence keywords. This effect persists despite our prompt-averaging regime, indicating that the gains derive from the uncertainty signal rather than prompt artifacts.

What the signals seem to capture
- Perplexity (1) is the most portable, reliably surfacing high-confidence dictionary anchors across Romance directions and several Germanic directions.
- KL divergence (2) is particularly valuable when moving between morphologically distant pairs (German, Russian), where divergence from a reference/confident distribution highlights robust choices under distributional shift.
- Negative entropy (3) rarely wins alone (only GPT pt→en), but contributes in settings where the tail of the distribution needs additional discounting (e.g., en→ru in GPT/Phi; several MediPhi into-English directions).
- Gini (4) often complements 1 or 2 by emphasizing probability mass concentration; it dominates MediPhi selections, suggesting model-specific calibration effects where inequality-aware confidence tracks downstream gains.

Practical selection policy
- Default starting point: Perplexity (1).
- Add KL (2) for Germanic/Slavic directions (both ways) and, more generally, when translating out of English into morphologically richer targets.
- Consider Gini (4) as an auxiliary—especially for MediPhi-like models that exhibit strong gains with mass-concentration signals.
- Use entropy (3) selectively when 1 (or 1+2) under-ranks informative terms (observed for Russian directions and select into-English cases).
- Keep k small (1–2) unless ablations show clear gains from larger contexts.

Takeaways
- No single uncertainty metric dominates universally, but perplexity (1) and KL (2) are the most transferable building blocks.
- Composite signals are the norm (mode: two metrics), yet well-calibrated models (e.g., Qwen) often succeed with a single signal.
- Language–direction asymmetry matters: into-English for Romance languages tolerates simpler selections; Germanic/Slavic directions benefit from adding KL and sometimes Gini.
- The combination patterns remain stable under prompt averaging, supporting the conclusion that uncertainty-guided keyword selection is both effective and robust for biomedical translation.

---
---

Combination Selection Across Languages

Using the dual-prompt scoring regime (source→English and English→source) and prompt-averaged uncertainty estimates per keyword, we identify, for each model–language pair, the uncertainty-metric combination that yields the best downstream translation after top-k context selection. The Metrics column in Tables 1–4 lists the winning combination(s) per setting; the reported COMET, BLEU, and chrF++ are the resulting translation scores under that choice. Aggregating across all 48 settings (12 language directions × 4 models), we observe that perplexity (metric 1) is the most prevalent signal (33/48 settings), followed by KL divergence (2) in 28/48, Gini (4) in 21/48, and negative entropy (3) in 17/48. In terms of combination size, single-metric selections occur in 14/48 settings, two-metric composites in 20/48, three-metric composites in 11/48, and all four metrics in 3/48, yielding an average of ≈2.06 metrics per winning selection. These counts indicate that composite signals are generally preferred, but well-calibrated models and/or certain language directions can succeed with a single metric.

Model-specific tendencies are clear. For gpt-4.1-nano, perplexity anchors most selections (9/12). KL divergence and Gini frequently augment perplexity, while negative entropy appears selectively. Notable non-perplexity choices include en→ru and fr→en, where KL+entropy (2,3) wins, and a single-metric entropy selection (3) uniquely wins for pt→en. MediPhi-Instruct_translation exhibits a distinct preference for Gini (4 in 9/12) with KL as a secondary signal (7/12); single-metric choices appear out of English (e.g., en→es: 4; en→fr: 2; en→ru: 4), and ru→en is the only case where all four metrics win together. Phi-3.5-mini-instruct is strongly perplexity-dominant (1 in 11/12), with KL and entropy contributing as auxiliaries and Gini rarely used; en→es is the lone all-four selection. Qwen2.5-14B-instruct leans most on KL (2 in 9/12) and often succeeds with single-metric selections: 2 alone for de→en and en→fr, and 1 alone for fr→en, it→en, and pt→en. Typical winning patterns for Qwen are 2 alone, 1 alone, or 1+2.

Language- and direction-specific regularities align with expected typological difficulty. For German, de→en consistently benefits from KL (2) across models (Qwen selects 2 alone), whereas en→de often centers on perplexity (1) but tends to add auxiliary signals (2/3/4) in non-GPT models, reflecting target-side morphological complexity. Among Romance languages, en→es and en→pt are reliably served by perplexity-centered choices, with en→pt selecting 1 in all four models. en→fr is split between 1 and 2, while en→it frequently augments 1 with Gini (4) or other auxiliaries. Into English, fr→en includes perplexity in 3/4 models; it→en commonly includes both 1 and 2 in 3/4 models; and pt→en is heterogeneous across models, with a unique entropy-only win for GPT. Russian directions systematically favor KL: en→ru includes 2 in 3/4 models (MediPhi uniquely prefers 4 alone), and ru→en includes 2 in all four models, with three models opting for composite selections (e.g., 1,2,4 for GPT and Qwen; 1,2,3,4 for MediPhi) and Phi opting for 2,3—consistent with the need for divergence- and dispersion-aware signals in Slavic directions.

These combination patterns persist under our prompt-averaging regime and interact meaningfully with context size. Across models and languages, the best-performing configurations typically peak at small k (often k = 1 or 2), indicating that uncertainty-guided pruning focuses the chain-of-dictionary on high-confidence anchors and removes noise introduced by low-confidence keywords. This effect holds despite averaging across two reciprocal prompt types, suggesting that the gains derive from the uncertainty signals rather than prompt artifacts. Notably, smaller k not only improves translation quality but also reduces computational overhead, aligning with our objective of strategic context reduction.

Interpreting the signals, perplexity emerges as the most portable indicator of confidence, particularly effective for Romance directions and several Germanic directions. KL divergence is especially valuable when translating between morphologically distant pairs (e.g., German and Russian), where divergence-sensitive criteria better distinguish robust lexical choices. Negative entropy rarely wins alone but contributes in settings where down-weighting long probability tails improves ranking, such as Russian directions and select into-English cases. Gini often complements 1 or 2 by emphasizing mass concentration and dominates in MediPhi, suggesting model-specific calibration effects that make inequality-aware confidence especially predictive of downstream gains.

A pragmatic selection policy follows from these observations. As a default, begin with perplexity (1) to rank keywords and keep the context small (k ∈ {1,2}). Add KL divergence (2) for Germanic/Slavic directions—both into and out of English—or whenever translation targets are morphologically richer. Consider Gini (4) as an auxiliary, particularly for models that resemble MediPhi in calibration, and deploy negative entropy (3) selectively when perplexity (or 1+2) under-ranks informative terms. In aggregate, no single metric dominates universally, but perplexity and KL provide the most transferable foundation. Composite selections are typically superior, yet single-metric strategies can succeed for well-calibrated models and easier directions. These findings substantiate our central claim: uncertainty-guided keyword selection, coupled with selective context size, reliably enhances biomedical translation quality while lowering computational cost.



---
---
Across models and languages, the best configurations typically peak at small k (1–2), and this persists under prompt averaging, indicating that uncertainty-guided pruning concentrates the chain-of-dictionary on high-confidence anchors, removes noise from low-confidence keywords, and reduces computational overhead. Perplexity (1) is the most portable confidence signal—especially effective for Romance directions and several Germanic ones—while KL divergence (2) is particularly valuable for morphologically distant pairs (e.g., German and Russian). Negative entropy (3) rarely wins alone but helps when down-weighting long probability tails (notably in Russian directions and select into-English cases). Gini (4) often complements 1 or 2 and dominates in MediPhi, suggesting model-specific calibration where mass-concentration cues are predictive. Practically, default to perplexity with k ∈ {1,2}; add KL for Germanic/Slavic directions or morphologically rich targets; consider Gini for MediPhi-like models; and use negative entropy when 1 or 1+2 under-rank informative terms. No single metric is universally optimal, but 1 and 2 are the most transferable; composites usually perform best, while single-metric strategies can succeed for well-calibrated models and easier directions.