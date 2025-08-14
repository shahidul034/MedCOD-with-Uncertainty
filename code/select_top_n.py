import json
from collections import defaultdict

def safe_avg(a, b):
    vals = [v for v in [a, b] if v is not None]
    return sum(vals) / len(vals) if vals else 0.0  # or float('inf') if you want to penalize missing data

def get_uncertain_keyword_chainsV2(src, dst, keywords, top_k, mn, metrics_to_use=None):
    if metrics_to_use is None:
        metrics_to_use = ["perplexity", "kl_divergence", "entropy", "gini"]

    valid_metrics = {"perplexity", "kl_divergence", "entropy", "gini"}
    metrics_to_use = [m for m in metrics_to_use if m in valid_metrics]
    if not metrics_to_use:
        raise ValueError("No valid metrics selected.")



    # === Load score data ===
    with open(f"/home/mshahidul/perplexity_paper/resultsV3/results_all_{mn}/{src}.json", 'r') as f:
        keyword_scores_list = json.load(f)
    # with open(doc_path, 'r') as f:
    #     documents = json.load(f)

    # === Language setup ===
    parts = src,dst  #doc_path.split("/")[-1].split(".")[0].split("_")[1:3]
    if 'en' in parts:
        lang1 = 'en'
        lang2 = [p for p in parts if p != 'en'][0]
    else:
        lang1, lang2 = sorted(parts)

    # === Convert keyword_scores_list to dictionary ===
    keyword_scores = {
        entry["keyword"]: entry["translations"]
        for entry in keyword_scores_list
    }

    # === Metric collection for normalization ===
    def extract_metrics_for_keyword(keyword_data):
        scores = keyword_data.get("translations", {})
        metrics_all_langs = []
        for lang, vals in scores.items():
            metrics_all_langs.append({
                    "perplexity": safe_avg(
                        vals.get("perplexity_english_prompt"),
                        vals.get("perplexity_localized_prompt")
                    ),
                    "kl_divergence": safe_avg(
                        vals.get("kl_divergence_english_prompt"),
                        vals.get("kl_divergence_localized_prompt")
                    ),
                    "entropy": -safe_avg(
                        vals.get("neg_entropy_english_prompt"),
                        vals.get("neg_entropy_localized_prompt")
                    ),
                    "gini": safe_avg(
                        vals.get("gini_confidence_english_prompt"),
                        vals.get("gini_confidence_localized_prompt")
                    )
                })
        return metrics_all_langs

    all_metric_values = defaultdict(list)
    for kw, data in keyword_scores.items():
        all_scores = extract_metrics_for_keyword({"translations": data})
        for score in all_scores:
            for metric, val in score.items():
                all_metric_values[metric].append(val)

    metric_minmax = {}
    for metric, values in all_metric_values.items():
        min_val, max_val = min(values), max(values)
        metric_minmax[metric] = (min_val, max_val)

    def minmax_normalize(val, min_val, max_val):
        return 0.0 if max_val - min_val == 0 else (val - min_val) / (max_val - min_val)

    def compute_normalized_uncertainty(keyword_data):
        metrics = extract_metrics_for_keyword(keyword_data)
        if not metrics:
            return float('inf')
        avg_metrics = {k: sum(d[k] for d in metrics) / len(metrics) for k in metrics[0]}
        normalized = {
            metric: minmax_normalize(avg_metrics[metric], *metric_minmax[metric])
            for metric in avg_metrics
        }
        score = 0.0
        for metric in metrics_to_use:
            if metric == "gini":
                score += (1 - normalized[metric])  # since lower gini = better
            else:
                score += normalized[metric]
        return score


    # === Rank and build chain ===
    keyword_uncertainty = []
    for kw in keywords:
        if kw not in keyword_scores:
            keyword_uncertainty.append((kw, float('inf')))
            continue
        score = compute_normalized_uncertainty({"translations": keyword_scores[kw]})
        keyword_uncertainty.append((kw, score))

    keyword_uncertainty.sort(key=lambda x: x[1], reverse=True)
    if len(keyword_uncertainty) < top_k:
        top_k = len(keyword_uncertainty)
    if top_k == 0:
        return ""
    if top_k < 0:
        top_k = len(keyword_uncertainty)
    top_k_keywords = [kw for kw, _ in keyword_uncertainty[:top_k]]

    result = []
    for kw in top_k_keywords:
        translations = {}
        for lang, values in keyword_scores[kw].items():
            translations[lang] = values.get("translation", None)
        result.append({
            "keyword": kw,
            "translations": translations
        })

    chains = []
    for res in result:
        translations = res["translations"]
        res["chain"] = f"'{translations[lang1]}' means '{translations[lang2]}'"
        chains.append(res["chain"])
    whole_chain = ". ".join(chains)
    return whole_chain





def get_uncertain_keyword_chainsV1(src, dst, keywords, top_k, mn):
    # === Load score data ===
    with open(f"/home/mshahidul/perplexity_paper/resultsV3/results_all_{mn}/{src}.json", 'r') as f:
        keyword_scores_list = json.load(f)
    # with open(doc_path, 'r') as f:
    #     documents = json.load(f)

    # === Language setup ===
    parts = src,dst  #doc_path.split("/")[-1].split(".")[0].split("_")[1:3]
    if 'en' in parts:
        lang1 = 'en'
        lang2 = [p for p in parts if p != 'en'][0]
    else:
        lang1, lang2 = sorted(parts)

    # === Convert keyword_scores_list to dictionary ===
    keyword_scores = {
        entry["keyword"]: entry["translations"]
        for entry in keyword_scores_list
    }

    # === Metric collection for normalization ===
    def extract_metrics_for_keyword(keyword_data):
        scores = keyword_data.get("translations", {})
        metrics_all_langs = []
        for lang, vals in scores.items():
            metrics_all_langs.append({
                    "perplexity": safe_avg(
                        vals.get("perplexity_english_prompt"),
                        vals.get("perplexity_localized_prompt")
                    ),
                    "kl_divergence": safe_avg(
                        vals.get("kl_divergence_english_prompt"),
                        vals.get("kl_divergence_localized_prompt")
                    ),
                    "entropy": -safe_avg(
                        vals.get("neg_entropy_english_prompt"),
                        vals.get("neg_entropy_localized_prompt")
                    ),
                    "gini": safe_avg(
                        vals.get("gini_confidence_english_prompt"),
                        vals.get("gini_confidence_localized_prompt")
                    )
                })
        return metrics_all_langs

    all_metric_values = defaultdict(list)
    for kw, data in keyword_scores.items():
        all_scores = extract_metrics_for_keyword({"translations": data})
        for score in all_scores:
            for metric, val in score.items():
                all_metric_values[metric].append(val)

    metric_minmax = {}
    for metric, values in all_metric_values.items():
        min_val, max_val = min(values), max(values)
        metric_minmax[metric] = (min_val, max_val)

    def minmax_normalize(val, min_val, max_val):
        return 0.0 if max_val - min_val == 0 else (val - min_val) / (max_val - min_val)

    def compute_normalized_uncertainty(keyword_data):
        metrics = extract_metrics_for_keyword(keyword_data)
        if not metrics:
            return float('inf')
        avg_metrics = {k: sum(d[k] for d in metrics) / len(metrics) for k in metrics[0]}
        normalized = {
            metric: minmax_normalize(avg_metrics[metric], *metric_minmax[metric])
            for metric in avg_metrics
        }
        return (
            normalized["perplexity"]
            + normalized["kl_divergence"]
            + normalized["entropy"]
            + (1 - normalized["gini"])
        )

    # === Rank and build chain ===
    keyword_uncertainty = []
    for kw in keywords:
        if kw not in keyword_scores:
            keyword_uncertainty.append((kw, float('inf')))
            continue
        score = compute_normalized_uncertainty({"translations": keyword_scores[kw]})
        keyword_uncertainty.append((kw, score))

    keyword_uncertainty.sort(key=lambda x: x[1], reverse=True)
    if len(keyword_uncertainty) < top_k:
        top_k = len(keyword_uncertainty)
    if top_k == 0:
        return ""
    if top_k < 0:
        top_k = len(keyword_uncertainty)
    top_k_keywords = [kw for kw, _ in keyword_uncertainty[:top_k]]

    result = []
    for kw in top_k_keywords:
        translations = {}
        for lang, values in keyword_scores[kw].items():
            translations[lang] = values.get("translation", None)
        result.append({
            "keyword": kw,
            "translations": translations
        })

    chains = []
    for res in result:
        translations = res["translations"]
        res["chain"] = f"'{translations[lang1]}' means '{translations[lang2]}'"
        chains.append(res["chain"])
    whole_chain = ". ".join(chains)
    return whole_chain








# ======================================================== old one
def get_uncertain_keyword_chains2(src, dst, keywords, top_k, mn):
    # === Load score data ===
    with open(f"/home/mshahidul/perplexity_paper/resultsV3/results_all_{mn}/{src}.json", 'r') as f:
        keyword_scores_list = json.load(f)
    # with open(doc_path, 'r') as f:
    #     documents = json.load(f)

    # === Language setup ===
    parts = src,dst  #doc_path.split("/")[-1].split(".")[0].split("_")[1:3]
    if 'en' in parts:
        lang1 = 'en'
        lang2 = [p for p in parts if p != 'en'][0]
    else:
        lang1, lang2 = sorted(parts)

    # === Convert keyword_scores_list to dictionary ===
    keyword_scores = {
        entry["keyword"]: entry["translations"]
        for entry in keyword_scores_list
    }

    # === Metric collection for normalization ===
    def extract_metrics_for_keyword(keyword_data):
        scores = keyword_data.get("translations", {})
        metrics_all_langs = []
        for lang, vals in scores.items():
            metrics_all_langs.append({
                "perplexity": (vals.get("perplexity_english_prompt", 0) + vals.get("perplexity_localized_prompt", 0)) / 2,
                "kl_divergence": (vals.get("kl_divergence_english_prompt", 0) + vals.get("kl_divergence_localized_prompt", 0)) / 2,
                "entropy": - (vals.get("neg_entropy_english_prompt", 0) + vals.get("neg_entropy_localized_prompt", 0)) / 2,
                "gini": (vals.get("gini_confidence_english_prompt", 0) + vals.get("gini_confidence_localized_prompt", 0)) / 2
            })
        return metrics_all_langs

    all_metric_values = defaultdict(list)
    for kw, data in keyword_scores.items():
        all_scores = extract_metrics_for_keyword({"translations": data})
        for score in all_scores:
            for metric, val in score.items():
                all_metric_values[metric].append(val)

    metric_minmax = {}
    for metric, values in all_metric_values.items():
        min_val, max_val = min(values), max(values)
        metric_minmax[metric] = (min_val, max_val)

    def minmax_normalize(val, min_val, max_val):
        return 0.0 if max_val - min_val == 0 else (val - min_val) / (max_val - min_val)

    def compute_normalized_uncertainty(keyword_data):
        metrics = extract_metrics_for_keyword(keyword_data)
        if not metrics:
            return float('inf')
        avg_metrics = {k: sum(d[k] for d in metrics) / len(metrics) for k in metrics[0]}
        normalized = {
            metric: minmax_normalize(avg_metrics[metric], *metric_minmax[metric])
            for metric in avg_metrics
        }
        return (
            normalized["perplexity"]
            + normalized["kl_divergence"]
            + normalized["entropy"]
            + (1 - normalized["gini"])
        )

    # === Rank and build chain ===
    keyword_uncertainty = []
    for kw in keywords:
        if kw not in keyword_scores:
            keyword_uncertainty.append((kw, float('inf')))
            continue
        score = compute_normalized_uncertainty({"translations": keyword_scores[kw]})
        keyword_uncertainty.append((kw, score))

    keyword_uncertainty.sort(key=lambda x: x[1], reverse=True)
    if len(keyword_uncertainty) < top_k:
        top_k = len(keyword_uncertainty)
    if top_k == 0:
        return ""
    if top_k < 0:
        top_k = len(keyword_uncertainty)
    top_k_keywords = [kw for kw, _ in keyword_uncertainty[:top_k]]

    result = []
    for kw in top_k_keywords:
        translations = {}
        for lang, values in keyword_scores[kw].items():
            translations[lang] = values.get("translation", None)
        result.append({
            "keyword": kw,
            "translations": translations
        })

    chains = []
    for res in result:
        translations = res["translations"]
        res["chain"] = f"'{translations[lang1]}' means '{translations[lang2]}'"
        chains.append(res["chain"])
    whole_chain = ". ".join(chains)
    return whole_chain





# ================================================= old one
def get_uncertain_keyword_chains2(src, dst, keywords, top_k, mn):
    # === Load score data ===
    with open(f"/home/mshahidul/perplexity_paper/resultsV3/results_all_{mn}/{src}.json", 'r') as f:
        keyword_scores_list = json.load(f)
    # with open(doc_path, 'r') as f:
    #     documents = json.load(f)

    # === Language setup ===
    parts = src,dst  #doc_path.split("/")[-1].split(".")[0].split("_")[1:3]
    if 'en' in parts:
        lang1 = 'en'
        lang2 = [p for p in parts if p != 'en'][0]
    else:
        lang1, lang2 = sorted(parts)

    # === Convert keyword_scores_list to dictionary ===
    keyword_scores = {
        entry["keyword"]: entry["translations"]
        for entry in keyword_scores_list
    }

    # === Metric collection for normalization ===
    def extract_metrics_for_keyword(keyword_data):
        scores = keyword_data.get("translations", {})
        metrics_all_langs = []
        for lang, vals in scores.items():
            metrics_all_langs.append({
                "perplexity": (vals.get("perplexity_english_prompt", 0) + vals.get("perplexity_localized_prompt", 0)) / 2,
                "kl_divergence": (vals.get("kl_divergence_english_prompt", 0) + vals.get("kl_divergence_localized_prompt", 0)) / 2,
                "entropy": - (vals.get("neg_entropy_english_prompt", 0) + vals.get("neg_entropy_localized_prompt", 0)) / 2,
                "gini": (vals.get("gini_confidence_english_prompt", 0) + vals.get("gini_confidence_localized_prompt", 0)) / 2
            })
        return metrics_all_langs

    all_metric_values = defaultdict(list)
    for kw, data in keyword_scores.items():
        all_scores = extract_metrics_for_keyword({"translations": data})
        for score in all_scores:
            for metric, val in score.items():
                all_metric_values[metric].append(val)

    metric_minmax = {}
    for metric, values in all_metric_values.items():
        min_val, max_val = min(values), max(values)
        metric_minmax[metric] = (min_val, max_val)

    def minmax_normalize(val, min_val, max_val):
        return 0.0 if max_val - min_val == 0 else (val - min_val) / (max_val - min_val)

    def compute_normalized_uncertainty(keyword_data):
        metrics = extract_metrics_for_keyword(keyword_data)
        if not metrics:
            return float('inf')
        avg_metrics = {k: sum(d[k] for d in metrics) / len(metrics) for k in metrics[0]}
        normalized = {
            metric: minmax_normalize(avg_metrics[metric], *metric_minmax[metric])
            for metric in avg_metrics
        }
        return (
            normalized["perplexity"]
            + normalized["kl_divergence"]
            + normalized["entropy"]
            + (1 - normalized["gini"])
        )

    # === Rank and build chain ===
    keyword_uncertainty = []
    for kw in keywords:
        if kw not in keyword_scores:
            keyword_uncertainty.append((kw, float('inf')))
            continue
        score = compute_normalized_uncertainty({"translations": keyword_scores[kw]})
        keyword_uncertainty.append((kw, score))

    keyword_uncertainty.sort(key=lambda x: x[1], reverse=True)
    if len(keyword_uncertainty) < top_k:
        top_k = len(keyword_uncertainty)
    if top_k == 0:
        return ""
    if top_k < 0:
        top_k = len(keyword_uncertainty)
    top_k_keywords = [kw for kw, _ in keyword_uncertainty[:top_k]]

    result = []
    for kw in top_k_keywords:
        translations = {}
        for lang, values in keyword_scores[kw].items():
            translations[lang] = values.get("translation", None)
        result.append({
            "keyword": kw,
            "translations": translations
        })

    chains = []
    for res in result:
        translations = res["translations"]
        res["chain"] = f"'{translations[lang1]}' means '{translations[lang2]}'"
        chains.append(res["chain"])
    whole_chain = ". ".join(chains)
    return whole_chain
