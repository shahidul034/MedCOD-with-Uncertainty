# import sys,os
# sys.path.append(os.path.abspath('/home/mshahidul/'))
# from gpu_selection import _gpu_selection_
# empty_gpu = _gpu_selection_()

import tqdm
import pandas as pd
import json
import torch
import warnings
import os
import json
from transformers import pipeline, AutoTokenizer, AutoModelForSeq2SeqLM
warnings.filterwarnings("ignore")
languages = {
    "de": "deu_Latn",   # German
    "en": "eng_Latn",   # English
    "es": "spa_Latn",   # Spanish
    "fr": "fra_Latn",   # French
    "it": "ita_Latn",   # Italian
    "pt": "por_Latn",   # Portuguese
    "ru": "rus_Cyrl"    # Russian
}
import argparse
parser = argparse.ArgumentParser(description="Translate keywords into different languages.")
parser.add_argument("--src_lang", type=str, default="", help="keywords file")
# parser.add_argument("--lang", type=str, default="en", help="language to translate from (default: en)")
args = parser.parse_args()
src_lang = args.src_lang


if src_lang=='en':
    src = "eng_Latn"  
elif src_lang=='es':
    src = "spa_Latn"
elif src_lang=='fr':
    src = "fra_Latn"
elif src_lang=='de':
    src = "deu_Latn"
elif src_lang=='pt':
    src = "por_Latn"  
elif src_lang=='it':
    src = "ita_Latn"
elif src_lang=='ru':
    src = "rus_Cyrl"

path=f"/home/mshahidul/perplexity_paper/new_pt_res/{src_lang}_keywords.json"
with open(path, "r") as f:
    data = json.load(f)
print("" + "="*50)
print(f"src_lang: {src_lang}")
print(f"path: {path}")
print("" + "="*50)
# Define NLLB-200 model for translation
model_name = "facebook/nllb-200-3.3B"
cache_directory = "/data/data_user_alpha/public_models"

device = torch.device(f"cuda:5" if torch.cuda.is_available() else "cpu")
model = AutoModelForSeq2SeqLM.from_pretrained(model_name, cache_dir=cache_directory, torch_dtype=torch.float16)
model.to(device)
tokenizer = AutoTokenizer.from_pretrained(model_name, cache_dir=cache_directory)
translator = pipeline("translation", model=model, tokenizer=tokenizer, device=device)

def translate_nllb(text,src,tgt):
    output = translator(text, src_lang=src, tgt_lang=tgt, max_length=400)
    return output[0]['translation_text']


def translate_different_languages(text,src):
    results = {}
    for key, value in languages.items():
        tgt=value  # Target language is the current key in the
        trans=translate_nllb(text, src, tgt)
        back_trans=translate_nllb(trans, tgt, src)
        results[key]={"direct":trans,"back":back_trans}
    return results

file_name = path.split("/")[-1]
output_file = f"/home/mshahidul/perplexity_paper/new_pt_res/{file_name.replace('.json', '_translations.json')}"
if os.path.exists(output_file):
    with open(output_file, "r") as f:
        all_keywords_translations = json.load(f)
else:
    all_keywords_translations = []


for keyword in tqdm.tqdm(data):
    if keyword in [d['keyword'] for d in all_keywords_translations]:
        continue
    # Translate the keyword to different languages
    translations = translate_different_languages(keyword, src)
    all_keywords_translations.append({
        "keyword": keyword,
        "translations": translations
    })
    if len(all_keywords_translations) % 10 == 0:
        print(f"Processed {len(all_keywords_translations)} keywords so far...")
        with open(output_file, "w") as f:
            json.dump(all_keywords_translations, f, indent=4, ensure_ascii=False)

             
with open(output_file, "w") as f:
    json.dump(all_keywords_translations, f, indent=4, ensure_ascii=False)