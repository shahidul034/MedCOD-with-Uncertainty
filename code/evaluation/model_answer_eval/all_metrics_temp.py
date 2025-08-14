import sys, os,argparse
sys.path.append(os.path.abspath('/home/mshahidul/'))
from gpu_selection import _gpu_selection_

parser = argparse.ArgumentParser()
parser.add_argument("--l", type=str, default="en")
parser.add_argument("--model_name", type=str, default="unsloth/Qwen2.5-0.5B-Instruct")
parser.add_argument("--cuda", type=str, default=None, help="CUDA device index")
args = parser.parse_args()
model_name = args.model_name
lang_code = args.l
src_lang=args.l
cuda=args.cuda
if cuda is not None:
    os.environ["CUDA_VISIBLE_DEVICES"] = cuda
else:
    _gpu_selection_()


import torch
import json
import argparse
import torch.nn.functional as F
from rich.progress import track
from transformers import AutoModelForCausalLM, AutoTokenizer
@torch.no_grad()
def compute_perplexity(
    prompt_text: str,
    translation_text: str,
    model,
    tokenizer,
    device: str = "cuda"
) -> float:
    """
    Compute Perplexity for a given prompt and reference translation.
    Formula (1): Perplexity = exp( -1/n * Σ_i log p(y_i | x, y_<i>) )
    """
    model.eval()
    device = torch.device(device)

    # Tokenize prompt and full sequence (prompt + translation)
    ids_prompt = tokenizer(prompt_text, return_tensors="pt").input_ids.to(device)
    ids_full   = tokenizer(prompt_text + " " + translation_text,
                           return_tensors="pt").input_ids.to(device)

    # Determine the length of the translation segment
    ref_len = ids_full.size(1) - ids_prompt.size(1)
    target_ids = ids_full[:, -ref_len:]

    # Forward pass on the full sequence
    outputs = model(ids_full)
    # Extract logits for positions corresponding to translation tokens
    logits = outputs.logits[:, -ref_len-1:-1, :]  # shape: [1, ref_len, V]

    # Convert logits to log-probabilities
    log_probs = F.log_softmax(logits, dim=-1)
    # Gather the log-prob at the true translation tokens
    lp_at_ref = torch.gather(log_probs,
                             2,
                             target_ids.unsqueeze(-1)
                            ).squeeze(-1)  # shape: [1, ref_len]

    # Compute average negative log-likelihood
    nll = - lp_at_ref.mean()
    perplexity = torch.exp(nll)
    # Return exponentiated NLL = Perplexity
    if torch.isnan(perplexity).any():
        return None
        # raise ValueError("NaN detected in perplexity computation")
    if torch.isinf(perplexity).any():
        # raise ValueError("Inf detected in perplexity computation")
        return None
    return perplexity.item()


@torch.no_grad()
def compute_kl_uniform(
    prompt_text: str,
    translation_text: str,
    model,
    tokenizer,
    device: str = "cuda"
) -> float:
    """
    Compute KL divergence between uniform distribution U and model output P.
    Formula (3): KL(U || P) = -1/V * Σ_j log(V * p(j))
    """
    model.eval()
    device = torch.device(device)

    # Tokenize prompt and full sequence
    ids_prompt = tokenizer(prompt_text, return_tensors="pt").input_ids.to(device)
    ids_full   = tokenizer(prompt_text + " " + translation_text,
                           return_tensors="pt").input_ids.to(device)

    # Compute length of translation segment
    ref_len = ids_full.size(1) - ids_prompt.size(1)

    # Forward pass and get logits for translation tokens
    outputs = model(ids_full)
    logits = outputs.logits[:, -ref_len-1:-1, :]  # [1, ref_len, V]
    probs  = F.softmax(logits, dim=-1)            # [1, ref_len, V]

    V = probs.size(-1)  # vocabulary size
    # Compute KL per position: - (1/V) * sum_j log(V * p_j)
    kl_per_pos = - (1.0 / V) * torch.log(V * probs).sum(dim=-1)  # [1, ref_len]
    # Return average over positions
    if torch.isnan(kl_per_pos).any():
        return None
        # raise ValueError("NaN detected in KL computation")
    if torch.isinf(kl_per_pos).any():
        return None
        # raise ValueError("Inf detected in KL computation")
    return kl_per_pos.mean().item()


@torch.no_grad()
def compute_neg_entropy(
    prompt_text: str,
    translation_text: str,
    model,
    tokenizer,
    device: str = "cuda"
) -> float:
    """
    Compute negative entropy of the model's output distribution.
    C^Entropy = Σ_j p(j) * log p(j)
    Higher values indicate lower uncertainty (higher confidence).
    """
    model.eval()
    device = torch.device(device)

    # Tokenize prompt and full sequence
    ids_prompt = tokenizer(prompt_text, return_tensors="pt").input_ids.to(device)
    ids_full   = tokenizer(prompt_text + " " + translation_text,
                           return_tensors="pt").input_ids.to(device)

    # Determine translation segment length
    ref_len = ids_full.size(1) - ids_prompt.size(1)

    # Forward pass to get logits
    outputs = model(ids_full)
    logits = outputs.logits[:, -ref_len-1:-1, :]  # [1, ref_len, V]
    probs  = F.softmax(logits, dim=-1)            # [1, ref_len, V]

    # Compute negative entropy per position: sum_j p_j * log(p_j)
    neg_ent = (probs * torch.log(probs)).sum(dim=-1)  # [1, ref_len]
    # Return average negative entropy
    if torch.isnan(neg_ent).any():
        # raise ValueError("NaN in negative entropy computation")
        return None
    if torch.isinf(neg_ent).any():
        # raise ValueError("Inf in negative entropy computation")
        return None
    return neg_ent.mean().item()


@torch.no_grad()
def compute_gini_confidence(
    prompt_text: str,
    translation_text: str,
    model,
    tokenizer,
    device: str = "cuda"
) -> float:
    """
    Compute Gini confidence: sum_j p(j)^2
    Higher values correspond to more peaked distributions (higher confidence).
    """
    model.eval()
    device = torch.device(device)

    # Tokenize prompt and full sequence
    ids_prompt = tokenizer(prompt_text, return_tensors="pt").input_ids.to(device)
    ids_full   = tokenizer(prompt_text + " " + translation_text,
                           return_tensors="pt").input_ids.to(device)

    # Compute translation length
    ref_len = ids_full.size(1) - ids_prompt.size(1)

    # Forward pass and extract logits
    outputs = model(ids_full)
    logits = outputs.logits[:, -ref_len-1:-1, :]  # [1, ref_len, V]
    probs  = F.softmax(logits, dim=-1)            # [1, ref_len, V]

    # Compute Gini per position: sum_j p_j^2
    gini = (probs ** 2).sum(dim=-1)  # [1, ref_len]
    # Return average Gini confidence
    if torch.isnan(gini).any():
        # raise ValueError("NaN detected in Gini computation")
        return None
    if torch.isinf(gini).any():
        # raise ValueError("Inf detected in Gini computation")
        return None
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
    # model, tokenizer = FastLanguageModel.from_pretrained(
    #     model_name=model_name,
    #     max_seq_length=2048,
    #     dtype=None,
    #     load_in_4bit=False
    # )

    # if tokenizer.pad_token is None:
    #     tokenizer.add_special_tokens({"pad_token": "<pad>"})
    #     model.resize_token_embeddings(len(tokenizer))
    #     model.config.pad_token_id = tokenizer.pad_token_id

    # tokenizer.padding_side = "right"
    # model_name = "unsloth/Qwen2.5-0.5B-Instruct"
    if model_name=="unsloth/Qwen2.5-14B-Instruct":
        from unsloth import FastLanguageModel
        model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=model_name,
        max_seq_length=2048,
        dtype=None,
        load_in_4bit=False
    )
        print("****************Model and tokenizer(Qwen 14B) loaded successfully****************")
    else:
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForCausalLM.from_pretrained(model_name                    
                                             ).to(torch.device("cuda" if torch.cuda.is_available() else "cpu"))
    return model, tokenizer


def main():
    
    
    model_path = model_name
    mn= model_path.split("/")[-1]
    lang_map = {"de": "German", "en": "English", "es": "Spanish", "fr": "French", "it": "Italian", "pt": "Portuguese", "ru": "Russian"}
    print("="*50)
    print(f"Processing language: {lang_code} || with model: {model_name}")
    print("="*50)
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
            ppl_en   = compute_perplexity(en_prompt,   translation, model, tokenizer)
            kl_en    = compute_kl_uniform(en_prompt,   translation, model, tokenizer)
            ent_en   = compute_neg_entropy(en_prompt,  translation, model, tokenizer)
            gini_en  = compute_gini_confidence(en_prompt, translation, model, tokenizer)

            ppl_loc  = compute_perplexity(loc_prompt,  keyword, model, tokenizer)
            kl_loc   = compute_kl_uniform(loc_prompt,  keyword, model, tokenizer)
            ent_loc  = compute_neg_entropy(loc_prompt, keyword, model, tokenizer)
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




