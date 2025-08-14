import numpy as np
import json

def perplexities(file_path,threshold=0.5):
    def read_perplexities_from_json(file_path):
        with open(file_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return np.array([item["perplexity"] for item in data]),data
    perplexities,data = read_perplexities_from_json(file_path)
    print(f"Total records: {len(data)}")
    norm_perplexities = (perplexities - perplexities.min()) / (perplexities.max() - perplexities.min())
    after_norm = [kw for kw, score in zip(data, norm_perplexities) if score > threshold]
    # count % above threshold
    count_above_threshold = sum(1 for score in norm_perplexities if score > threshold)
    total_count = len(norm_perplexities)
    percentage_above_threshold = (count_above_threshold / total_count) * 100 if total_count > 0 else 0
    print(f"***************Percentage of perplexities above threshold({threshold}): {percentage_above_threshold:.2f}%")
    return after_norm

import json
import os
def generate_chain_of_dict(src,dst,threshold):
    path=f"/home/mshahidul/perplexity_paper/data/extract_keywords_gpt4o_mini/{src}2{dst}_{src}_{dst}.json"
    with open(path, "r", encoding="utf-8") as f_en:
        data = json.load(f_en)
    print(f"Loaded {len(data)} records.")
    
    keywords_json=perplexities(f"/home/mshahidul/perplexity_paper/data/perplexity_results_only_key/{src}_perplexity_results.json",threshold=threshold)
    print(f"Loaded {len(keywords_json)} records from the {src} perplexity keywords file.")

    def get_translations(keyword):
        for record in keywords_json:
            if record["keyword"] == keyword:
                return record["translations"]
        return None
    
    
    full_results = []
    import tqdm
    for record in tqdm.tqdm(data):
        keywords = record["keywords"]
        chains=[]
        for keyword in (keywords):
            chain=[]
            translations = get_translations(keyword)
            if translations:
                if "en" in translations.keys():
                    chain.append(f"'{translations['en']}'")
                keys=sorted(translations.keys())
                for key in keys:
                    if key != "en":
                        chain.append(f"'{translations[key]}'")
                chain_full = " means ".join(chain)
                chains.append(chain_full)
        whole_chains = ". ".join(chains)
        full_results.append({
            **record,
            "keyword_chains": whole_chains
        })
    return full_results

def get_least_confident_translations(keyword, lang_code, BOTTOM_K=3):
    JSON_PATH = f"/home/mshahidul/perplexity_paper/results/KL_results/all_keywords/{lang_code}/{lang_code}_merged_results.json"
    with open(JSON_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)
    
    for item in data:
        if item["keyword"] == keyword:
            sorted_translations = sorted(
                item["translations"].items(),
                key=lambda kv: kv[1]["confidence"]
            )
            return {lang: info["translation"] for lang, info in sorted_translations[:BOTTOM_K]}

    # print(f"Keyword '{keyword}' not found.")
    return None


def generate_chain_of_dictV2(src,dst,BOTTOM_K=3):
    path=f"/home/mshahidul/perplexity_paper/data/extract_keywords_gpt4o_mini/{src}2{dst}_{src}_{dst}.json"
    with open(path, "r", encoding="utf-8") as f_en:
        data = json.load(f_en)
    print(f"Loaded {len(data)} records.")
    
    full_results = []
    import tqdm
    for record in tqdm.tqdm(data):
        keywords = record["keywords"]
        chains=[]
        for keyword in (keywords):
            chain=[]
            translations = get_least_confident_translations(keyword,src, BOTTOM_K=BOTTOM_K)
            if translations:
                if "en" in translations.keys():
                    chain.append(f"'{translations['en']}'")
                keys=sorted(translations.keys())
                for key in keys:
                    if key != "en":
                        chain.append(f"'{translations[key]}'")
                chain_full = " means ".join(chain)
                chains.append(chain_full)
        whole_chains = ". ".join(chains)
        full_results.append({
            **record,
            "keyword_chains": whole_chains
        })
    return full_results


src = "en"
dst = "es"
BOTTOM_K = 0
original_file = generate_chain_of_dictV2(src, dst, BOTTOM_K=BOTTOM_K)
t=original_file[0]['keyword_chains']
print(len(original_file), "records found with keyword chains.")
if t == "":
    print("No keyword chains found.")
else:
    print(f"Keyword chains: {t}")