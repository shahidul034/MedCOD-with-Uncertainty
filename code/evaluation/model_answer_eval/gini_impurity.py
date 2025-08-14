import sys, os
sys.path.append(os.path.abspath('/home/mshahidul/'))
from gpu_selection import _gpu_selection_
_gpu_selection_()

import json, argparse, torch, torch.nn.functional as F
from unsloth import FastLanguageModel
from transformers import AutoTokenizer
from rich.progress import track
import numpy as np

@torch.no_grad()
def compute_sentence_gini(input_text, generated_text, model, tokenizer, device='cuda'):
    model.eval()
    device = torch.device(device)

    # Tokenize input and generated sequence
    input_ids_prompt = tokenizer(input_text, return_tensors="pt").input_ids.to(device)
    input_ids_gen = tokenizer(generated_text, return_tensors="pt").input_ids.to(device)

    gini_values = []
    for i in range(1, input_ids_gen.shape[1]):  # For each generated token (starting from index 1)
        # Build input up to token i-1 (causal)
        full_input = torch.cat([input_ids_prompt, input_ids_gen[:, :i]], dim=1)

        outputs = model(full_input)
        logits = outputs.logits[:, -1, :]  # logits for the next token
        probs = torch.softmax(logits, dim=-1)

        # Compute Gini impurity: 1 - sum(p^2)
        gini = 1 - torch.sum(probs ** 2, dim=-1).item()
        gini_values.append(gini)

    avg_gini = sum(gini_values) / len(gini_values)
    return avg_gini
   

def load_model_and_tokenizer(model_name):
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=model_name,
        max_seq_length=2048,
        dtype=None,
        load_in_4bit=True
    )

    if tokenizer.pad_token is None:
        tokenizer.add_special_tokens({"pad_token": "<pad>"})
        model.resize_token_embeddings(len(tokenizer))
        model.config.pad_token_id = tokenizer.pad_token_id

    tokenizer.padding_side = "right"
    return model, tokenizer

localized_prompt_map = {
    "de": "Die Übersetzung von '{keyword}' auf Deutsch ist ",
    "es": "La traducción de '{keyword}' en español es ",
    "fr": "La traduction de '{keyword}' en français est ",
    "it": "La traduzione di '{keyword}' in italiano è ",
    "pt": "A tradução de '{keyword}' em português é ",
    "ru": "Перевод слова '{keyword}' на русский язык — это ",
    "en": "The translation of '{keyword}' in English is ",  # keep English as fallback
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--l", type=str, default="en")
    args = parser.parse_args()

    lang_code = args.l
    model_path = "unsloth/Qwen2.5-14B-Instruct"
    lang_map = {"de": "German", "en": "English", "es": "Spanish", "fr": "French", "it": "Italian", "pt": "Portuguese", "ru": "Russian"}

    input_path = f"/home/mshahidul/perplexity_paper/data/after_equiV2_back_trans/{lang_code}_keywords_after_equi_check.json"
    output_dir = f"/home/mshahidul/perplexity_paper/resultsV3/gini_resultsV1"
    save_path = f"{output_dir}/{lang_code}_gini.json"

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
        if keyword in [i["keyword"] for i in formatted]:
            continue
        input_texts, output_texts, lang_keys = [], [], []

        for lang, translation in item["translations"].items():
            prompt = f"The translation of '{keyword}' in {lang_map[lang]} is "
            input_texts.append(prompt)
            output_texts.append(translation)
            lang_keys.append(lang)

        dict_item = {}
        for lang, input_text, output_text in zip(lang_keys, input_texts, output_texts):
            # English prompt (default)
            en_prompt = f"The translation of '{keyword}' in {lang_map[lang]} is "

            # Localized prompt
            localized_prompt = localized_prompt_map.get(lang, en_prompt).format(keyword=keyword)
            print(f"en_prompt: {en_prompt}")
            print(f"localized_prompt: {localized_prompt}")
            assert False
            # Compute both Gini scores
            gini_en = compute_sentence_gini(en_prompt, output_text, model, tokenizer, device)
            gini_local = compute_sentence_gini(localized_prompt, output_text, model, tokenizer, device)

            dict_item[lang] = {
                "translation": item["translations"][lang],
                "gini_impurity_english_prompt": gini_en,
                "gini_impurity_localized_prompt": gini_local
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

