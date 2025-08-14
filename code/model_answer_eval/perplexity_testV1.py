import sys
import os
sys.path.append(os.path.abspath('/home/mshahidul/'))
from gpu_selection import _gpu_selection_
_gpu_selection_()

from unsloth import FastLanguageModel
from transformers import AutoTokenizer
import torch

model_name = "unsloth/Qwen2.5-14B-Instruct"


# Load model in 4-bit
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name = model_name,
    max_seq_length = 2048,
    dtype = torch.float16,
    load_in_4bit = True,
    trust_remote_code = True,
)

FastLanguageModel.for_inference(model)  # Enable inference mode (no gradient)
import math

def compute_perplexity(sentence):
    inputs = tokenizer(sentence, return_tensors="pt").to(model.device)
    input_ids = inputs["input_ids"]

    with torch.no_grad():
        outputs = model(input_ids, labels=input_ids)
        loss = outputs.loss

    return math.exp(loss.item())

import json
import tqdm
def perplexity_check(src):
    full_output = []
    with open(f"/home/mshahidul/perplexity_paper/data/after_equiV2_back_trans/{src}_keywords_after_equi_check.json", "r", encoding="utf-8") as f:
        data_after_equi = json.load(f)
    for item in tqdm.tqdm(data_after_equi):
        keyword = item["keyword"]
        txt = f"The term '{keyword}' is related to"
        ppl= compute_perplexity(txt)
        full_output.append({
                # "keyword": keyword,
                **item,
                "perplexity": ppl
            })
    save_path = f"/home/mshahidul/perplexity_paper/data/perplexity_cnt/{src}_perplexity_results.json"
    with open(save_path, "w", encoding="utf-8") as f:
        json.dump(full_output, f, indent=4, ensure_ascii=False)

import argparse
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compute perplexity for keywords")
    parser.add_argument("--src", type=str, required=True, help="Source language code (e.g., 'en', 'es', 'fr')")
    args = parser.parse_args()
    
    src = args.src
    perplexity_check(src)
    print(f"Perplexity results saved to /home/mshahidul/perplexity_paper/data/perplexity_cnt/{src}_perplexity_results.json")

