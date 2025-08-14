import os
import sys
sys.path.append(os.path.abspath('/home/mshahidul/'))
from gpu_selection import _gpu_selection_
_gpu_selection_
import tqdm
import pandas as pd
import json
import torch
import warnings
import requests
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

# Define NLLB-200 model for translation
model_name = "facebook/nllb-200-3.3B"
cache_directory = "/data/data_user_alpha/public_models"

device = torch.device("cuda:4" if torch.cuda.is_available() else "cpu")
model = AutoModelForSeq2SeqLM.from_pretrained(model_name, cache_dir=cache_directory, torch_dtype=torch.float16)
model.to(device)
tokenizer = AutoTokenizer.from_pretrained(model_name, cache_dir=cache_directory)

translator = pipeline("translation", model=model, tokenizer=tokenizer, device=device)

def translate_nllb(text,src,tgt):
    output = translator(text, src_lang=src, tgt_lang=tgt, max_length=400)
    return output[0]['translation_text']

def translate_keywords(path):
    # Load the JSON data
    with open(path, "r") as f:
        data = json.load(f)
    output_data = []
    # url = "https://huggingface.co/datasets/shahidul034/wmt-dataset/raw/main/wmt-24_testing/en2es_en_es(english_keywords).json"
    # response = requests.get(path)
    # data = response.json() 
    org=(path.split("/")[-1].split("_")[0]).split("2")[0] 
    tran_lang=(path.split("/")[-1].split("_")[0]).split("2")[1]
    for x in tqdm.tqdm(data):
        keywords = x['keywords']
        all_keywords_translated = {}
        for keyword in keywords:
            dict1={}
            for tgt, lang in languages.items():
                if org == tgt:
                    continue
                tran_nllb = translate_nllb(keyword,languages[org],languages[tgt])
                back_tran_nllb = translate_nllb(tran_nllb,languages[tgt],languages[org])
                
                dict1[f"{org}_{tgt}"] = tran_nllb
                dict1[f"{tgt}_{org}"] = back_tran_nllb
            
            all_keywords_translated[keyword] = dict1
            
        output_data.append({
            "id": x['id'],
            f"{org}":x[f"{org}"],
            f"{tran_lang}":x[f"{tran_lang}"],
            "keywords": x['keywords'],
            "translated_keywords": all_keywords_translated
        })
    # Save the output data to a JSON file
    output_file = f"/home/mshahidul/perplexity_paper/new_pt_res/translated_keywords_{org}_{tran_lang}.json"
    with open(output_file, "w") as f:
        json.dump(output_data, f, indent=4)
    print(f"Translated keywords saved to {output_file}")

import argparse
parser = argparse.ArgumentParser(description="Translate keywords using NLLB-200 model")
parser.add_argument("--path", type=str, required=True, help="Path to the JSON file containing keywords")
args = parser.parse_args()
__path__ = args.path
translate_keywords(__path__)