import sys
import os
import argparse
from select_top_n import get_uncertain_keyword_chainsV2  
parser = argparse.ArgumentParser(description="Run inference function with given text.")
parser.add_argument("--src", type=str, help="source language")
parser.add_argument("--dst", type=str, help="destination language")
parser.add_argument("--inf_proc", type=str, help="Inference procedure")
parser.add_argument("--finetune", type=str, help="Whether to use finetuned model or not")
parser.add_argument("--top_k", type=float, default=3, help="Threshold for perplexity filtering")
parser.add_argument("--cuda", type=str, default=None, help="CUDA device to use")
parser.add_argument("--metrics_to_use", type=str, required=True, help="Metrics to use for evaluation")

args = parser.parse_args()
top_k = int(args.top_k)
src = args.src
dst = args.dst
inference_proc = args.inf_proc
cuda = args.cuda
metrics_to_use = args.metrics_to_use
sys.path.append(os.path.abspath('/home/mshahidul/'))
from gpu_selection import _gpu_selection_
if cuda is not None:
    os.environ["CUDA_VISIBLE_DEVICES"] = cuda
    print(f"🎮🎮 Using CUDA device: {cuda}")
else:
    _gpu_selection_()


def result_save_huggingface(file_path):
    from huggingface_hub import HfApi
    file_name = os.path.basename(file_path)
    api = HfApi()
    repo_id = f"shahidul034/wmt-dataset"
    api.upload_file(
        path_or_fileobj=file_path,
        path_in_repo=f"results/v1/{file_name}",
        repo_id=repo_id,
        repo_type="dataset"
    )
    print(f"Results uploaded to Hugging Face Hub: {repo_id}")

import json
from rich.progress import track
metrics_to_use_convert = {1: "perplexity", 2: "kl_divergence", 3: "entropy", 4: "gini"}
metrics_to_use_full = [metrics_to_use_convert[int(m)] for m in metrics_to_use]

max_seq_length, dtype, load_in_4bit = 4092, None, True

if args.finetune == "T": 
    model_name = f"shahidul034/Qwen2.5-14B-Instruct_{src}-{dst}_alpaca" 
else:
    model_name = f"unsloth/Qwen2.5-14B-Instruct"
mn=(model_name.split("/")[-1]).replace(f"_{src}-{dst}_alpaca", "")
###########################
if args.inf_proc == "prompt":
    txt = "finetune_" + 'with_context'
    if "_alpaca" not in model_name: 
        txt = "without_finetune_" + 'with_context'
else:
    txt = "finetune_" + "no_context"
    if "_alpaca" not in model_name:
        txt = "without_finetune_" + "no_context"
if args.top_k == 0:
    if "_alpaca" in model_name:
        txt = "finetune_" + "no_context"
    else:
        txt = "without_finetune_" + "no_context"
###########################



alpaca_prompt = """Below is an instruction that describes a task, paired with an input that provides further context. Write a response that appropriately completes the request.
                    ### Instruction:
                    {}

                    ### Input:
                    {}

                    ### Response:
                    {}"""



original_file_path = f"/home/mshahidul/perplexity_paper/data/extract_keywords_gpt4o_mini/{src}2{dst}_{src}_{dst}.json"
if not os.path.exists(original_file_path):
    print(f"File not found: {original_file_path}")
    exit(1)
with open(original_file_path, "r", encoding="utf-8") as f:
    original_file = json.load(f)

save_path = f"/home/mshahidul/perplexity_paper/top_k_testing/files/{metrics_to_use}"
os.makedirs(save_path, exist_ok=True)
save_path = f"{save_path}/{src}2{dst}_{txt}_{top_k}_{mn}_alpaca.json"
if os.path.exists(f"{save_path}"):
    with open(f"{save_path}", "r") as f:
        total_score = json.load(f)
        print(f"Loaded existing keywords, total entries: {len(total_score)}**********************")
else:
    total_score = []
if len(original_file) == len(total_score):
    print(f"✅✅✅ {len(total_score)} || {src}2{dst}")
    exit(0)

from unsloth import FastLanguageModel
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name=model_name,
    max_seq_length=max_seq_length,
    dtype=None,
    load_in_4bit=True,
)
FastLanguageModel.for_inference(model)
# Measure token lengths of reference translations
ref_token_lengths = []
for entry in original_file:
    ref = entry[dst]
    tokens = tokenizer.encode(ref, add_special_tokens=False)
    ref_token_lengths.append(len(tokens))

import numpy as np
mean_len = np.mean(ref_token_lengths)
median_len = np.median(ref_token_lengths)
max_len = np.max(ref_token_lengths)
p95_len = np.percentile(ref_token_lengths, 95)

# print(f"\n--- Token Stats for Reference Translations ---")
# print(f"Mean token length: {mean_len:.2f}")
# print(f"Median token length: {median_len}")
# print(f"95th percentile token length: {p95_len}")
# print(f"Max token length: {max_len}")

def inference(ques, context, direct, src_lang, dst_lang):
    if not direct:
        if context == "":
            prompt = f'Translate the following {src_lang} text into {dst_lang} naturally and accurately:'
        else:
            prompt = f'''Chain of dictionary:
            {context}
            Using the above context to translate the following {src_lang} text into {dst_lang} naturally and accurately:'''
    else:
        prompt = f'Translate the following {src_lang} text into {dst_lang} naturally and accurately:'

    inputs = tokenizer(
        [
            alpaca_prompt.format(
                f"{prompt}",  # instruction
                ques,  # input
                "",  # output - leave this blank for generation!
            )
        ], return_tensors="pt").to("cuda")
    optimal_max_new_tokens = int(p95_len) + 10 
    outputs = model.generate(**inputs, max_new_tokens=optimal_max_new_tokens, temperature=0.2, top_p=0.9, top_k=32, do_sample=True)
    ans = tokenizer.batch_decode(outputs)
    start_marker = '### Response:\n'
    end_marker = '<|im_end|>'

    start_index = ans[0].find(start_marker) + len(start_marker)
    end_index = ans[0].find(end_marker)
    response = ans[0][start_index:end_index].strip()
    return response.split("\n\n")[0].replace("<|im_end|>", "").strip()



lang_convert = {
    "en": "English",
    "es": "Spanish",
    "fr": "French",
    "de": "German",
    "it": "Italian",
    "pt": "Portuguese",
    "ru": "Russian"
}
print(f'''
###############################               
#  🍀 {model_name}
#  🍀 {txt} 
#  🍀 {src} to {dst} 
#  🍀 {metrics_to_use_full} 
# 🍀 {top_k}                     
###############################
''')
for line in track(original_file,description=f"{src}2{dst}_top_{top_k}_g{cuda}"):
    if line[src] in [dat[src] for dat in total_score]:
        print(f"Skipping as it already exists in the results.")
        continue
    try:
        # print("ok1")
        context = get_uncertain_keyword_chainsV2(src, dst, line["keywords"], top_k, mn,metrics_to_use_full)
        # print("ok2")
        # print(context)
        # assert False
        if inference_proc == "prompt":
            hypothesis_text = inference(line[src], context, False, lang_convert[src], lang_convert[dst])
        elif inference_proc == "direct":
            hypothesis_text = inference(line[src], context, True, lang_convert[src], lang_convert[dst])
        else:
            exit()

        total_score.append({
            **line,
            "hypothesis_text": hypothesis_text
        })

        if len(total_score) % 10 == 0:
            print(f"🎯🎯🎯 Processed {len(total_score)} entries so far...")
            with open(f"{save_path}", "w") as f:
                json.dump(total_score, f, indent=4, ensure_ascii=False)
    except Exception as e:
        print("❌❌❌: ", e)
        exit()

with open(f"{save_path}", "w") as f:
    json.dump(total_score, f, indent=4, ensure_ascii=False)
    print(f"✅✅✅ {len(total_score)} || {src}2{dst}")



