import sys, os
sys.path.append(os.path.abspath('/home/mshahidul/'))
from gpu_selection import _gpu_selection_
_gpu_selection_()

import json, argparse, torch, torch.nn.functional as F
from unsloth import FastLanguageModel
from transformers import AutoTokenizer
from rich.progress import track

@torch.no_grad()
def compute_perplexity_between_ref_and_gen(input_text, reference_text, model, tokenizer, device='cuda'):
    model.eval()
    device = torch.device(device)
    print(f"input_text + \" \" + reference_text: {input_text} + \" \" + {reference_text}")
    # Tokenize prompt and full sequence (prompt + reference)
    input_ids_prompt = tokenizer(input_text, return_tensors="pt").input_ids.to(device)
    input_ids_full = tokenizer(input_text + " " + reference_text, return_tensors="pt").input_ids.to(device)

    ref_len = input_ids_full.shape[1] - input_ids_prompt.shape[1]
    reference_target_ids = input_ids_full[:, -ref_len:]

    outputs = model(input_ids_full)
    logits = outputs.logits[:, -ref_len-1:-1, :]  # shift for next-token prediction

    log_probs = F.log_softmax(logits, dim=-1)

    # Gather log probs at the reference target tokens
    log_probs_at_ref = torch.gather(log_probs, 2, reference_target_ids.unsqueeze(-1)).squeeze(-1)

    nll = -log_probs_at_ref.mean()

    return nll.item()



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
    output_dir = f"/home/mshahidul/perplexity_paper/resultsV3/KL_resultsV1"
    save_path = f"{output_dir}/{lang_code}_KL.json"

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
            
            # Compute both KL scores
            kl_en = compute_perplexity_between_ref_and_gen(en_prompt, output_text, model, tokenizer, device)
            kl_local = compute_perplexity_between_ref_and_gen(localized_prompt, output_text, model, tokenizer, device)
            assert False
            dict_item[lang] = {
                "translation": item["translations"][lang],
                "kl_divergence_english_prompt": kl_en,
                "kl_divergence_localized_prompt": kl_local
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
