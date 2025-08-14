###########################
import sys,os
sys.path.append(os.path.abspath('/home/mshahidul/'))
from gpu_selection import _gpu_selection_
_gpu_selection_()
############################

import json
import tqdm
import requests
from unsloth import FastModel
from unsloth.chat_templates import get_chat_template
import argparse
import os



parser = argparse.ArgumentParser(description="translation check keywords from medical texts.")
parser.add_argument("--lang", type=str, default="en", help="Language code")
parser.add_argument("--shard", type=int, default=0, help="Shard index to process")
args = parser.parse_args()
lang = args.lang
shard = args.shard

file_path = f"/home/mshahidul/perplexity_paper/new_pt_res/{lang}_keywords_translations.json"
print(f"Processing file: {file_path}")
file_name = os.path.basename(file_path).split(".")[0]
with open(file_path, "r") as f:
    data = json.load(f)
#convert into dataset dictionary
from datasets import Dataset
data = Dataset.from_list(data)
dataset = data.shard(num_shards=5, index=shard)

max_seq_length=2048
model, tokenizer = FastModel.from_pretrained(
    model_name = "unsloth/gemma-3-27b-it-unsloth-bnb-4bit",
    max_seq_length = 2048,
    load_in_4bit = True,
    load_in_8bit = False,
    full_finetuning = False,
)
tokenizer = get_chat_template(
    tokenizer,
    chat_template = "gemma-3",
)
FastModel.for_inference(model)

def equivalence_check(phrase1, phrase2):
    prompt = f'''
                Compare the two terms and determine if they have the same meaning.

                Original: {phrase1}
                Back-Translated: {phrase2}

                Do they mean the same thing? Reply with only one word: "Yes" or "No".
            '''   

    messages = [{
            "role": "user",
            "content": [{
                "type" : "text",
                "text" : f"{prompt}",
            }]
        }]
    text = tokenizer.apply_chat_template(
            messages,
            add_generation_prompt = True,
    )
    outputs = model.generate(
        **tokenizer([text], return_tensors = "pt").to("cuda"),
        max_new_tokens = 32, temperature = 0.2, top_p = 0.9, top_k = 32
    )
    return tokenizer.batch_decode(outputs)[0]
temp_folder = f"/home/mshahidul/perplexity_paper/new_pt_res"
os.makedirs(temp_folder, exist_ok=True)
save_path = f"{temp_folder}/{file_name.replace('_keywords_translations.json', '')}_equivalence_check_shard_{shard}.json"

if os.path.exists(f"{save_path}"):
    with open(f"{save_path}", "r") as f:
        output = json.load(f)
        print(f"Loaded existing keywords, total entries: {len(output)}**********************")
else:
    output = []


success_count = 0
error_count = 0

for item in tqdm.tqdm(dataset):
    translations = item['translations']
    if item['keyword'] in [d['keyword'] for d in output]:
        print(f"Keyword already processed, skipping...")
        continue
    new_dict = {}
    try:
        for key, value in translations.items():
            ans = equivalence_check(item['keyword'], value['back'])
        
            if 'Yes' in ans or 'yes' in ans:
                new_dict[key] = value['direct']
                
        if not (len(new_dict) == 0):
            output.append({
                "keyword": item['keyword'],
                "translations": new_dict
            })
            success_count += 1
        if len(output) % 20 == 0:
            print(f"Processed {len(output)} entries so far...(equivalence check)")
            
            with open(f"{save_path}", "w") as f:
                json.dump(output, f, indent=4, ensure_ascii=False)
        
    except Exception as e:
        print(f"Error processing item: {e}")
        error_count += 1
        continue

print(f"Completed processing shard. Total entries with keywords: {len(output)} (equivalence check)")

with open(f"{save_path}", "w") as f:
    json.dump(output, f, indent=4, ensure_ascii=False)
