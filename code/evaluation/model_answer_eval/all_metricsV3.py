import sys, os
sys.path.append(os.path.abspath('/home/mshahidul/'))
from gpu_selection import _gpu_selection_
_gpu_selection_()

import torch
import torch.nn.functional as F
from unsloth import FastLanguageModel
import math
import json
from transformers import AutoModelForCausalLM, AutoTokenizer
# ✅ Load model
# model_name = "unsloth/Qwen2.5-0.5B-Instruct"
# model, tokenizer = FastLanguageModel.from_pretrained(
#     model_name=model_name,
#     max_seq_length=4096,
#     dtype=None,
#     load_in_4bit=False,
# )

# tokenizer.padding_side = "right"
# if tokenizer.pad_token is None:
#     tokenizer.add_special_tokens({'pad_token': '<pad>'})
#     model.resize_token_embeddings(len(tokenizer))
#     model.config.pad_token_id = tokenizer.pad_token_id

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load a small pretrained model for demonstration
model_name = "unsloth/Qwen2.5-0.5B-Instruct"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(model_name).to(device)
model.eval()

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ✅ Language templates & names
language_names = {
    "en": {"de": "German", "es": "Spanish"},
    "de": {"en": "Englisch"},
    "es": {"en": "inglés"},
}
prompt_templates = {
    "en": "The translation of '{{keyword}}' in {target_lang} is ",
    "de": "Die Übersetzung von '{{keyword}}' auf {target_lang} ist ",
    "es": "La traducción de '{{keyword}}' en {target_lang} es ",
}
localized_prompt_map = {}

for src_lang in language_names:
    for tgt_lang in language_names[src_lang]:
        key = f"{src_lang}_{tgt_lang}"
        template = prompt_templates[src_lang].replace("{{keyword}}", "{{keyword}}")
        localized_prompt_map[key] = template.format(target_lang=language_names[src_lang][tgt_lang])

# ✅ Metric functions
# Define metric computation functions
@torch.no_grad()
def compute_perplexity(prompt_text, translation_text, model, tokenizer, device='cuda'):
    # Tokenize and move to device
    ids_prompt = tokenizer(prompt_text, return_tensors="pt").input_ids.to(device)
    ids_full = tokenizer(prompt_text + " " + translation_text, return_tensors="pt").input_ids.to(device)

    ref_len = ids_full.size(1) - ids_prompt.size(1)
    target_ids = ids_full[:, -ref_len:]

    # Forward pass
    outputs = model(ids_full)
    logits = outputs.logits[:, -ref_len-1:-1, :]

    log_probs = F.log_softmax(logits, dim=-1)
    lp_at_ref = torch.gather(log_probs, 2, target_ids.unsqueeze(-1)).squeeze(-1)
    nll = -lp_at_ref.mean()
    return torch.exp(nll).item()

@torch.no_grad()
def compute_kl_uniform(prompt_text, translation_text, model, tokenizer, device='cuda', eps=1e-8):
    ids_prompt = tokenizer(prompt_text, return_tensors="pt").input_ids.to(device)
    ids_full = tokenizer(prompt_text + " " + translation_text, return_tensors="pt").input_ids.to(device)

    # print(prompt_text)
    # print(prompt_text + " " + translation_text)

    ref_len = ids_full.size(1) - ids_prompt.size(1)
    outputs = model(ids_full)
    logits = outputs.logits[:, ids_prompt.size(1)-1:-1, :]
    probs = F.softmax(logits, dim=-1).clamp(min=eps)
    V = probs.size(-1)

    log_probs = torch.log(probs)
    kl_vals = - (1.0 / V) * log_probs.sum(dim=-1) + math.log(V)
    return kl_vals.mean().item()

@torch.no_grad()
def compute_neg_entropy(prompt_text, translation_text, model, tokenizer, device='cuda', eps=1e-8):
    ids_prompt = tokenizer(prompt_text, return_tensors="pt").input_ids.to(device)
    ids_full = tokenizer(prompt_text + " " + translation_text, return_tensors="pt").input_ids.to(device)

    ref_len = ids_full.size(1) - ids_prompt.size(1)
    outputs = model(ids_full)
    start = ids_prompt.size(1) - 1
    end = ids_full.size(1) - 1
    logits = outputs.logits[:, start:end, :]
    probs = F.softmax(logits, dim=-1).clamp(min=eps)

    log_probs = torch.log(probs)
    neg_ent = (probs * log_probs).sum(dim=-1)
    return neg_ent.mean().item()

@torch.no_grad()
def compute_gini_confidence(prompt_text, translation_text, model, tokenizer, device='cuda'):
    ids_prompt = tokenizer(prompt_text, return_tensors="pt").input_ids.to(device)
    ids_full = tokenizer(prompt_text + " " + translation_text, return_tensors="pt").input_ids.to(device)

    ref_len = ids_full.size(1) - ids_prompt.size(1)
    outputs = model(ids_full)
    logits = outputs.logits[:, -ref_len-1:-1, :]
    probs = F.softmax(logits, dim=-1)

    gini = (probs ** 2).sum(dim=-1)
    return gini.mean().item()
# ✅ Example data
example_data = [
    {"keyword": "apple", "translations": {"de": "Apfel", "es": "manzana"}},
    {"keyword": "house", "translations": {"de": "Haus", "es": "casa"}}
]

# ✅ Compute metrics
results = []
for item in example_data:
    keyword = item["keyword"]
    result_item = {"keyword": keyword, "translations": {}}

    for lang_code, translation in item["translations"].items():
        # English prompt
        en_prompt = f"The translation of '{keyword}' in {language_names['en'][lang_code]} is "

        # Localized prompt: from English to Target
        key = f"en_{lang_code}"
        loc_prompt = localized_prompt_map[key].replace("{{keyword}}", keyword)

        # Get metrics
        metrics = {
            "translation": translation,
            "perplexity_en": compute_perplexity(en_prompt, translation, model, tokenizer),
            "perplexity_local": compute_perplexity(loc_prompt, translation, model, tokenizer),
            "kl_en": compute_kl_uniform(en_prompt, translation, model, tokenizer),
            "kl_local": compute_kl_uniform(loc_prompt, translation, model, tokenizer),
            "neg_entropy_en": compute_neg_entropy(en_prompt, translation, model, tokenizer),
            "neg_entropy_local": compute_neg_entropy(loc_prompt, translation, model, tokenizer),
            "gini_en": compute_gini_confidence(en_prompt, translation, model, tokenizer),
            "gini_local": compute_gini_confidence(loc_prompt, translation, model, tokenizer),
        }

        result_item["translations"][lang_code] = metrics
    results.append(result_item)

# ✅ Print results
print(json.dumps(results, indent=2, ensure_ascii=False))
