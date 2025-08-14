import sys
import os
sys.path.append(os.path.abspath('/home/mshahidul/'))
from gpu_selection import _gpu_selection_
_gpu_selection_()

from transformers import AutoTokenizer, AutoModelForCausalLM
import torch
import json
import torch.nn.functional as F
from transformers import BitsAndBytesConfig
@torch.no_grad()
def compute_confidence_for_outputs(input_text, output_texts, model_name_or_path, batch_size=4):
    # Load model and tokenizer
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # model = AutoModelForCausalLM.from_pretrained(model_name_or_path, torch_dtype=torch.float16).to(device)
    bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",  # or "fp4" for newer models
            bnb_4bit_compute_dtype=torch.float16,  # or torch.bfloat16 if supported
            bnb_4bit_use_double_quant=True
        )

    model = AutoModelForCausalLM.from_pretrained(
        model_name_or_path,
        quantization_config=bnb_config,
        device_map="auto"
    )
    tokenizer = AutoTokenizer.from_pretrained(model_name_or_path, padding=True)
    
    if tokenizer.pad_token is None:
        tokenizer.add_special_tokens({"pad_token": "<pad>"})
        model.resize_token_embeddings(len(tokenizer))
        model.config.pad_token_id = tokenizer.pad_token_id
    
    tokenizer.padding_side = "right"
    model.eval()

    # Tokenize input text (prompt)
    input_encoded = tokenizer(input_text, return_tensors="pt", add_special_tokens=False)
    input_ids = input_encoded['input_ids'].squeeze(0)
    input_attention_mask = input_encoded['attention_mask'].squeeze(0)
    input_length = input_attention_mask.sum().item()

    # Tokenize output texts
    output_tokenized = tokenizer(
        output_texts,
        return_tensors="pt",
        padding=True,
        truncation=True,
        add_special_tokens=False,
    )
    output_ids = output_tokenized['input_ids']
    output_attention_mask = output_tokenized['attention_mask']

    # Concatenate prompt + each output
    full_ids = []
    full_attention = []
    for i in range(len(output_texts)):
        combined_ids = torch.cat((input_ids, output_ids[i]), dim=0)
        combined_mask = torch.cat((input_attention_mask, output_attention_mask[i]), dim=0)
        full_ids.append(combined_ids)
        full_attention.append(combined_mask)

    full_ids = torch.nn.utils.rnn.pad_sequence(full_ids, batch_first=True, padding_value=tokenizer.pad_token_id)
    full_attention = torch.nn.utils.rnn.pad_sequence(full_attention, batch_first=True, padding_value=0)

    # Run model inference
    full_ids = full_ids.to(device)
    full_attention = full_attention.to(device)
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        logits = model(full_ids, attention_mask=full_attention).logits
        logits = logits[:, input_length:, :]
        log_probs = F.log_softmax(logits, dim=-1)
        logprob_sum = log_probs.sum(dim=-1).to("cpu").float()
    
    # Confidence computation
    def confidence_logprob_sum(logprob_sum, attention_mask, V):
        V_tensor = torch.tensor(V, dtype=logprob_sum.dtype, device=logprob_sum.device)
        conf = -1 / V * logprob_sum - torch.log(V_tensor)
        valid_conf = conf * attention_mask
        return (valid_conf.sum(dim=-1) / attention_mask.sum(dim=-1)).tolist()
    
    confidences = confidence_logprob_sum(logprob_sum, output_attention_mask, model.config.vocab_size)
    return confidences

import argparse
import json
import os
parser = argparse.ArgumentParser(description="Compute confidence scores for translations")
parser.add_argument("--l", type=str, default="en", help="Language code for the translations")
parser.add_argument("--shard_number", type=int, default=0, help="Shard number to process (0-9)")
args = parser.parse_args()
l = args.l
shard_number = args.shard_number
path=f"/home/mshahidul/perplexity_paper/data/after_equiV2_back_trans/{l}_keywords_after_equi_check.json"
src_lang=path.split("/")[-1].split("_")[0] 
os.makedirs(f"/home/mshahidul/perplexity_paper/results/KL_results/{src_lang}", exist_ok=True)
save_path = f"/home/mshahidul/perplexity_paper/results/KL_results/{src_lang}/{src_lang}_shard_{shard_number}_results.json"
formatted = []
if os.path.exists(f"{save_path}"):
    with open(f"{save_path}", "r", encoding="utf-8") as f:
        formatted = json.load(f)
        print(f"Loaded existing results, total entries: {len(formatted)}")


with open(f"{path}", "r", encoding="utf-8") as f:
    data = json.load(f)

# Total size
total = len(data)

# Compute base shard size
base_size = total // 10
remainder = total % 10

shards = []
start = 0

for i in range(10):
    extra = 1 if i < remainder else 0  # Distribute the remainder over the first few shards
    end = start + base_size + extra
    shards.append(data[start:end])
    start = end


print(f"Total shards: {len(shards)}")
print(f"Processing shard {shard_number + 1} of {len(shards)}")


# Simple language name map
lang_map = {
    "de": "German",
    "en": "English",
    "es": "Spanish",
    "fr": "French",
    "it": "Italian",
    "pt": "Portuguese",
    "ru": "Russian"
}
from rich.progress import track
model_path = "unsloth/Qwen2.5-14B-Instruct"  
for item in track(shards[shard_number], description="Processing keywords"):
    keyword = item["keyword"]
    dict_item = {}
    for lang, translation in item["translations"].items():
        prompt = f"The translation of '{keyword}' in {lang_map[lang]} is"
        scores = compute_confidence_for_outputs(prompt, [translation], model_path)
        dict_item[lang] = {
            "translation": translation,
            "confidence": scores[0]
        }
    formatted.append({
            "keyword": keyword,
            "translations": dict_item
    })
    if len(formatted) % 50 == 0:
        print(f"Processed {len(formatted)} items so far...")
# Save the formatted data to a new JSON file

output_file = f"{save_path}"
with open(output_file, "w", encoding="utf-8") as f:
    json.dump(formatted, f, ensure_ascii=False, indent=4)

