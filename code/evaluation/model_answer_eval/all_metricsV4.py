import sys, os
# sys.path.append(os.path.abspath('/home/mshahidul/'))
# from gpu_selection import _gpu_selection_
# # _gpu_selection_()

from unsloth import FastLanguageModel
import torch,math
import json
import argparse
import torch.nn.functional as F
from rich.progress import track


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# ✅ Metric functions
@torch.no_grad()
def compute_perplexity_top_p(
    prompt_text,
    translation_text,
    model,
    tokenizer,
    device="cuda",
    p_threshold: float = 0.99,
    eps: float = 1e-8,
):
    """
    Compute approximate perplexity over the reference tokens,
    using only top tokens whose cumulative prob ≥ p_threshold.
    """
    model.eval()
    device = torch.device(device)

    # Tokenize prompt and full input
    ids_prompt = tokenizer(prompt_text, return_tensors="pt").input_ids.to(device)
    ids_full = tokenizer(prompt_text + " " + translation_text,
                         return_tensors="pt").input_ids.to(device)

    ref_len = ids_full.size(1) - ids_prompt.size(1)
    target_ids = ids_full[:, -ref_len:]  # reference tokens

    # Get model output logits
    logits = model(ids_full).logits[:, -ref_len - 1:-1, :]  # [1, ref_len, vocab_size]
    probs = F.softmax(logits, dim=-1)  # [1, ref_len, vocab_size]

    log_probs_at_targets = []

    for t in range(ref_len):
        p = probs[0, t]  # [vocab_size]
        
        # Sort by probability descending
        sorted_probs, sorted_indices = torch.sort(p, descending=True)
        cumulative_probs = torch.cumsum(sorted_probs, dim=0)

        # Determine top-k indices covering p_threshold
        mask = cumulative_probs <= p_threshold
        topk = mask.sum().item() + 1
        topk_indices = sorted_indices[:topk]  # actual token indices

        # Get target token ID at this position
        target_token_id = target_ids[0, t].item()

        if target_token_id in topk_indices:
            prob = p[target_token_id].clamp(min=eps)
            log_prob = torch.log(prob)
        else:
            # If not in top-k, assign log(eps) as punishment
            log_prob = torch.log(torch.tensor(eps, device=device))

        log_probs_at_targets.append(log_prob)

    log_probs_at_targets = torch.stack(log_probs_at_targets)  # [ref_len]
    nll = -log_probs_at_targets.mean()
    perplexity = torch.exp(nll)
    if torch.isnan(perplexity).any():
        raise ValueError("NaN detected in perplexity computation")
    if torch.isinf(perplexity).any():
        raise ValueError("Inf detected in perplexity computation")
    return perplexity.item()

import math

@torch.no_grad()
def compute_kl_uniform_top_p(
    prompt_text,
    translation_text,
    model,
    tokenizer,
    device="cuda",
    p_threshold: float = 0.99,
    eps: float = 1e-8,
):
    """
    Computes KL(U_top_p || P_top_p), where top_p tokens cover p_threshold of probability mass.

    KL(U || P) = -1/k * sum(log(p_i)) + log(k), over top-p mass tokens.
    """
    model.eval()
    device = torch.device(device)

    # Tokenize
    ids_prompt = tokenizer(prompt_text, return_tensors="pt").input_ids.to(device)
    ids_full = tokenizer(prompt_text + " " + translation_text,
                         return_tensors="pt").input_ids.to(device)

    ref_len = ids_full.size(1) - ids_prompt.size(1)

    # Forward pass
    outputs = model(ids_full)
    logits = outputs.logits[:, ids_prompt.size(1)-1:-1, :]  # [1, ref_len, V]
    probs = F.softmax(logits, dim=-1)  # [1, ref_len, V]
    
    batch_size, seq_len, vocab_size = probs.shape
    kl_per_pos = []

    for t in range(seq_len):  # Process each position separately
        p = probs[0, t]  # [vocab_size]

        # Sort probs descending
        sorted_probs, sorted_indices = torch.sort(p, descending=True)

        # Cumulative probability
        cum_probs = torch.cumsum(sorted_probs, dim=0)

        # Select top tokens that reach threshold
        mask = cum_probs <= p_threshold
        # Make sure we always include at least one token
        topk = mask.sum().item() + 1

        selected_probs = sorted_probs[:topk].clamp(min=eps)  # [topk]
        log_probs = torch.log(selected_probs)
        
        # Compute KL(U || P_topk)
        kl_t = - (1.0 / topk) * log_probs.sum() + math.log(topk)
        kl_per_pos.append(kl_t)

    kl_per_pos = torch.stack(kl_per_pos)  # [seq_len]

    if torch.isnan(kl_per_pos).any():
        raise ValueError("NaN detected in KL computation")
    if torch.isinf(kl_per_pos).any():
        raise ValueError("Inf detected in KL computation")

    return kl_per_pos.mean().item()


@torch.no_grad()
def compute_neg_entropy_top_p(
    prompt_text,
    translation_text,
    model,
    tokenizer,
    device="cuda",
    p_threshold: float = 0.99,
    eps: float = 1e-8,
):
    """
    Approximate negative entropy using only top tokens that cumulatively
    cover ≥ p_threshold of probability mass.
    """
    model.eval()
    device = torch.device(device)

    # Tokenize
    ids_prompt = tokenizer(prompt_text, return_tensors="pt").input_ids.to(device)
    ids_full = tokenizer(prompt_text + " " + translation_text,
                         return_tensors="pt").input_ids.to(device)

    ref_len = ids_full.size(1) - ids_prompt.size(1)
    logits = model(ids_full).logits[:, ids_prompt.size(1) - 1:-1, :]  # [1, ref_len, V]

    probs = F.softmax(logits, dim=-1)  # [1, ref_len, V]
    batch_size, seq_len, vocab_size = probs.shape
    neg_entropy_per_pos = []

    for t in range(seq_len):
        p = probs[0, t]  # [vocab_size]

        # Sort probs descending
        sorted_probs, _ = torch.sort(p, descending=True)
        cumulative_probs = torch.cumsum(sorted_probs, dim=0)

        # Find how many tokens keep cumulative prob under threshold
        mask = cumulative_probs <= p_threshold
        topk = mask.sum().item() + 1  # include one more to cross threshold

        selected_probs = sorted_probs[:topk].clamp(min=eps)
        log_selected_probs = torch.log(selected_probs)

        # Negative entropy: sum(p * log(p)) over selected tokens
        neg_entropy = (selected_probs * log_selected_probs).sum()
        neg_entropy_per_pos.append(neg_entropy)

    neg_entropy_per_pos = torch.stack(neg_entropy_per_pos)  # [seq_len]

    if torch.isnan(neg_entropy_per_pos).any():
        raise ValueError("NaN in negative entropy computation")
    if torch.isinf(neg_entropy_per_pos).any():
        raise ValueError("Inf in negative entropy computation")

    return neg_entropy_per_pos.mean().item()

@torch.no_grad()
def compute_gini_confidence(prompt_text, translation_text, model, tokenizer):
    ids_prompt = tokenizer(prompt_text, return_tensors="pt").input_ids.to(device)
    ids_full = tokenizer(prompt_text + " " + translation_text, return_tensors="pt").input_ids.to(device)
    ref_len = ids_full.size(1) - ids_prompt.size(1)
    logits = model(ids_full).logits[:, -ref_len - 1:-1, :]
    probs = F.softmax(logits, dim=-1)
    gini = (probs ** 2).sum(dim=-1)
    if torch.isnan(gini).any():
        raise ValueError("NaN detected in Gini computation")
    if torch.isinf(gini).any():
        raise ValueError("Inf detected in Gini computation")
    return gini.mean().item()



# localized_prompt_map = {
#     "en_de": "Die Übersetzung von '{keyword}' auf Englisch ist ",     # Englisch = English in German
#     "en_es": "La traducción de '{keyword}' en inglés es ",            # inglés = English in Spanish
#     "en_fr": "La traduction de '{keyword}' en anglais est ",          # anglais = English in French
#     "en_it": "La traduzione di '{keyword}' in inglese è ",            # inglese = English in Italian
#     "en_pt": "A tradução de '{keyword}' em inglês é ",                # inglês = English in Portuguese
#     "en_ru": "Перевод слова '{keyword}' на английский язык — это ",   # английский язык = English in Russian
#     "en_en": "The translation of '{keyword}' in English is ",         # English is already in English
# }

language_names = {
    "en": {
        "en": "English", "de": "German", "es": "Spanish", "fr": "French", "it": "Italian", "pt": "Portuguese", "ru": "Russian"
    },
    "de": {
        "en": "Englisch", "de": "Deutsch", "es": "Spanisch", "fr": "Französisch", "it": "Italienisch", "pt": "Portugiesisch", "ru": "Russisch"
    },
    "es": {
        "en": "inglés", "de": "alemán", "es": "español", "fr": "francés", "it": "italiano", "pt": "portugués", "ru": "ruso"
    },
    "fr": {
        "en": "anglais", "de": "allemand", "es": "espagnol", "fr": "français", "it": "italien", "pt": "portugais", "ru": "russe"
    },
    "it": {
        "en": "inglese", "de": "tedesco", "es": "spagnolo", "fr": "francese", "it": "italiano", "pt": "portoghese", "ru": "russo"
    },
    "pt": {
        "en": "inglês", "de": "alemão", "es": "espanhol", "fr": "francês", "it": "italiano", "pt": "português", "ru": "russo"
    },
    "ru": {
        "en": "английский язык", "de": "русский язык", "es": "испанский язык", "fr": "французский язык", "it": "итальянский язык", "pt": "португальский язык", "ru": "русский язык"
    }
}
# Sentence templates per source language
prompt_templates = {
    "en": "The translation of '{{keyword}}' in {target_lang} is ",
    "de": "Die Übersetzung von '{{keyword}}' auf {target_lang} ist ",
    "es": "La traducción de '{{keyword}}' en {target_lang} es ",
    "fr": "La traduction de '{{keyword}}' en {target_lang} est ",
    "it": "La traduzione di '{{keyword}}' in {target_lang} è ",
    "pt": "A tradução de '{{keyword}}' em {target_lang} é ",
    "ru": "Перевод слова '{{keyword}}' на {target_lang} — это "
}

localized_prompt_map = {}

for src_lang in language_names:
    for tgt_lang in language_names[src_lang]:
        # Forward: from src_lang to tgt_lang
        key_forward = f"{src_lang}_{tgt_lang}"
        template_forward = prompt_templates[src_lang].replace("{{keyword}}", "{{keyword}}")
        formatted_forward = template_forward.format(target_lang=language_names[src_lang][tgt_lang])
        localized_prompt_map[key_forward] = formatted_forward

        # Reverse: from tgt_lang to src_lang
        key_reverse = f"{tgt_lang}_{src_lang}"
        template_reverse = prompt_templates[tgt_lang].replace("{{keyword}}", "{{keyword}}")
        formatted_reverse = template_reverse.format(target_lang=language_names[tgt_lang][src_lang])
        localized_prompt_map[key_reverse] = formatted_reverse



def load_model_and_tokenizer(model_name):
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=model_name,
        max_seq_length=2048,
        dtype=None,
        load_in_4bit=False
    )

    if tokenizer.pad_token is None:
        tokenizer.add_special_tokens({"pad_token": "<pad>"})
        model.resize_token_embeddings(len(tokenizer))
        model.config.pad_token_id = tokenizer.pad_token_id

    tokenizer.padding_side = "right"
    return model, tokenizer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--l", type=str, default="en")
    parser.add_argument("--model_name", type=str, default="unsloth/Qwen2.5-0.5B-Instruct")
    args = parser.parse_args()
    model_name = args.model_name
    lang_code = args.l
    src_lang=args.l
    
    model_path = model_name
    mn= model_path.split("/")[-1]
    lang_map = {"de": "German", "en": "English", "es": "Spanish", "fr": "French", "it": "Italian", "pt": "Portuguese", "ru": "Russian"}
    print("="*70)
    print(f"Processing language: {lang_code} || with model: {model_name}")
    print("="*70)
    input_path = f"/home/mshahidul/perplexity_paper/data/after_equiV2_back_trans/{lang_code}_keywords_after_equi_check.json"
    output_dir = f"/home/mshahidul/perplexity_paper/resultsV3/results_all_{mn}"
    save_path = f"{output_dir}/{lang_code}.json"

    os.makedirs(output_dir, exist_ok=True)

    with open(input_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    if os.path.exists(save_path):
        with open(save_path, "r", encoding="utf-8") as f:
            formatted = json.load(f)
    else:
        formatted = []

    model, tokenizer = load_model_and_tokenizer(model_path)
    print(">>> Model and tokenizer loaded with Unsloth.")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.eval()

    for item in track(data, description="Processing keywords"):
        keyword = item["keyword"]
        src_lang = args.l

        if keyword in [i["keyword"] for i in formatted]:
            continue

        input_texts, output_texts, lang_keys = [], [], []

        for tgt_lang, translation in item["translations"].items():
            # Build prompt for English (neutral) evaluation
            en_prompt = f"The translation of '{keyword}' in {lang_map[tgt_lang]} is "
            input_texts.append((tgt_lang, en_prompt))
            output_texts.append(translation)
            lang_keys.append(tgt_lang)

        dict_item = {}

        for tgt_lang, translation in item["translations"].items():
        # General English prompt
            en_prompt = f"The translation of '{keyword}' in {language_names['en'][tgt_lang]} is "

            # Localized prompt (from prebuilt map)
            key = f"{src_lang}_{src_lang}"
            loc_prompt = localized_prompt_map[key].format(keyword=translation)
           
            # reverse_key = f"{tgt_lang}_{src_lang}"
            # loc_prompt = localized_prompt_map[reverse_key].format(keyword=translation)

            # print(src_lang,"-->", tgt_lang)
            # print(f"{en_prompt} --> {translation}")
            # print(f"{loc_prompt} --> {keyword}")
            # assert False
            # Compute metrics (translation is always the output)
            ppl_en   = compute_perplexity_top_p(en_prompt,   translation, model, tokenizer)
            kl_en    = compute_kl_uniform_top_p(en_prompt,   translation, model, tokenizer)
            ent_en   = compute_neg_entropy_top_p(en_prompt,  translation, model, tokenizer)
            gini_en  = compute_gini_confidence(en_prompt, translation, model, tokenizer)

            ppl_loc  = compute_perplexity_top_p(loc_prompt,  keyword, model, tokenizer)
            kl_loc   = compute_kl_uniform_top_p(loc_prompt,  keyword, model, tokenizer)
            ent_loc  = compute_neg_entropy_top_p(loc_prompt, keyword, model, tokenizer)
            gini_loc = compute_gini_confidence(loc_prompt, keyword, model, tokenizer)

            dict_item[tgt_lang] = {
                "translation": translation,
                "kl_divergence_english_prompt": kl_en,
                "kl_divergence_localized_prompt": kl_loc,
                "perplexity_english_prompt": ppl_en,
                "perplexity_localized_prompt": ppl_loc,
                "neg_entropy_english_prompt": ent_en,
                "neg_entropy_localized_prompt": ent_loc,
                "gini_confidence_english_prompt": gini_en,
                "gini_confidence_localized_prompt": gini_loc
            }



        formatted.append({"keyword": keyword, "translations": dict_item})

        if len(formatted) % 10 == 0:
            print(f"Processed {len(formatted)} items so far...")
            with open(save_path, "w", encoding="utf-8") as f:
                json.dump(formatted, f, ensure_ascii=False, indent=4)

    with open(save_path, "w", encoding="utf-8") as f:
        json.dump(formatted, f, ensure_ascii=False, indent=4)


if __name__ == "__main__":
    main()




