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
def compute_confidence_for_outputs(input_texts, output_texts, model, tokenizer, device):
    batch_size = len(input_texts)

    # Tokenize inputs
    inputs = tokenizer(input_texts, return_tensors="pt", padding=True, truncation=True, add_special_tokens=False)
    outputs = tokenizer(output_texts, return_tensors="pt", padding=True, truncation=True, add_special_tokens=False)

    input_ids, input_masks = inputs["input_ids"], inputs["attention_mask"]
    output_ids, output_masks = outputs["input_ids"], outputs["attention_mask"]
    input_lens = input_masks.sum(dim=1)

    full_ids, full_masks = [], []
    for i in range(batch_size):
        ids = torch.cat((input_ids[i], output_ids[i]), dim=0)
        mask = torch.cat((input_masks[i], output_masks[i]), dim=0)
        full_ids.append(ids)
        full_masks.append(mask)

    full_ids = torch.nn.utils.rnn.pad_sequence(full_ids, batch_first=True, padding_value=tokenizer.pad_token_id).to(device)
    full_masks = torch.nn.utils.rnn.pad_sequence(full_masks, batch_first=True, padding_value=0).to(device)

    with torch.autocast("cuda", dtype=torch.float16):
        logits = model(full_ids, attention_mask=full_masks).logits
    log_probs = F.log_softmax(logits, dim=-1)

    confidences = []
    vocab_size = model.config.vocab_size

    for i in range(batch_size):
        target_len = output_masks[i].sum().item()
        logprob_slice = log_probs[i, input_lens[i]:input_lens[i]+target_len]
        logprob_sum = logprob_slice.gather(1, output_ids[i, :target_len].unsqueeze(-1).to(device)).squeeze(-1).sum()
        confidence = (-logprob_sum / vocab_size - torch.log(torch.tensor(vocab_size, dtype=torch.float))).item()
        confidences.append(confidence)

    return confidences


def load_model_and_tokenizer(model_name):
    # Load model using Unsloth
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=model_name,
        max_seq_length=2048,
        dtype=None,  # Defaults to bfloat16 on Ampere+
        load_in_4bit=True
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
    parser.add_argument("--shard_number", type=int, default=0)
    args = parser.parse_args()

    lang_code = args.l
    shard_num = args.shard_number
    model_path = "unsloth/Qwen2.5-14B-Instruct"
    lang_map = {"de": "German", "en": "English", "es": "Spanish", "fr": "French", "it": "Italian", "pt": "Portuguese", "ru": "Russian"}

    # Paths
    input_path = f"/home/mshahidul/perplexity_paper/data/after_equiV2_back_trans/{lang_code}_keywords_after_equi_check.json"
    output_dir = f"/home/mshahidul/perplexity_paper/results/KL_results/{lang_code}"
    os.makedirs(output_dir, exist_ok=True)
    save_path = f"{output_dir}/{lang_code}_shard_{shard_num}_results.json"

    with open(input_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    shards = np.array_split(data, 10)
    shard_data = list(shards[shard_num])

    if os.path.exists(save_path):
        with open(save_path, "r", encoding="utf-8") as f:
            formatted = json.load(f)
    else:
        formatted = []

    model, tokenizer = load_model_and_tokenizer(model_path)
    print(">>> Model and tokenizer loaded with Unsloth.")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.eval()

    for item in track(shard_data, description="Processing keywords"):
        keyword = item["keyword"]
        if keyword in [i["keyword"] for i in formatted]:
            continue
        input_texts, output_texts, lang_keys = [], [], []

        for lang, translation in item["translations"].items():
            prompt = f"The translation of '{keyword}' in {lang_map[lang]} is"
            input_texts.append(prompt)
            output_texts.append(translation)
            lang_keys.append(lang)

        scores = compute_confidence_for_outputs(input_texts, output_texts, model, tokenizer, device)
        dict_item = {lang: {"translation": item["translations"][lang], "confidence": conf}
                     for lang, conf in zip(lang_keys, scores)}

        formatted.append({"keyword": keyword, "translations": dict_item})

        if len(formatted) % 20 == 0:
            print(f"Processed {len(formatted)} items so far...")
            with open(save_path, "w", encoding="utf-8") as f:
                json.dump(formatted, f, ensure_ascii=False, indent=4)

    with open(save_path, "w", encoding="utf-8") as f:
        json.dump(formatted, f, ensure_ascii=False, indent=4)


if __name__ == "__main__":
    main()
