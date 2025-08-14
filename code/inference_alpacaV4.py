import sys
import os
import argparse
from select_top_n import get_uncertain_keyword_chains  
parser = argparse.ArgumentParser(description="Run inference function with given text.")
parser.add_argument("--src", type=str, help="source language")
parser.add_argument("--dst", type=str, help="destination language")
parser.add_argument("--inf_proc", type=str, help="Inference procedure")
parser.add_argument("--finetune", type=str, help="Whether to use finetuned model or not")
parser.add_argument("--top_k", type=float, default=3, help="Threshold for perplexity filtering")
parser.add_argument("--cuda", type=str, default=None, help="CUDA device to use")
parser.add_argument("--model_name", type=str, default="unsloth/Qwen2.5-14B-Instruct", help="Model name to use for inference")
args = parser.parse_args()
top_k = int(args.top_k)
src = args.src
dst = args.dst
inference_proc = args.inf_proc
cuda = args.cuda
model_name = args.model_name
sys.path.append(os.path.abspath('/home/mshahidul/'))
from gpu_selection import _gpu_selection_
if cuda is not None:
    os.environ["CUDA_VISIBLE_DEVICES"] = cuda
    print(f"Using CUDA device: {cuda}")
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
from unsloth import FastLanguageModel
import evaluate
import sacrebleu
from rich.progress import track


max_seq_length, dtype, load_in_4bit = 4092, None, True

# if args.finetune == "T": 
#     model_name = f"shahidul034/Qwen2.5-14B-Instruct_{src}-{dst}_alpaca" 
# else:
#     model_name = f"unsloth/Qwen2.5-14B-Instruct"
mn=model_name.split("/")[-1]
###########################
if args.inf_proc == "prompt":
    txt = "finetune_" + 'with_context'
    if "_alpaca" not in model_name: 
        txt = "without_finetune_" + 'with_context'
else:
    txt = "finetune_" + "no_context"
    if "_alpaca" not in model_name:
        txt = "without_finetune_" + "no_context"
###########################

print(f'''
###############################               
#  {model_name}
#  {txt} 
#  {src} to {dst}                        
###############################
''')

alpaca_prompt = """Below is an instruction that describes a task, paired with an input that provides further context. Write a response that appropriately completes the request.
                    ### Instruction:
                    {}

                    ### Input:
                    {}

                    ### Response:
                    {}"""

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name=model_name,
    max_seq_length=max_seq_length,
    dtype=None,
    load_in_4bit=True,
)
FastLanguageModel.for_inference(model)

# url = f"https://huggingface.co/datasets/shahidul034/wmt-dataset/resolve/main/testing_data/{src}2{dst}_{src}_{dst}_COD.json"
# response = requests.get(url)
# response.raise_for_status()
# original_file = response.json()



# Load the original file /home/mshahidul/perplexity_paper/data/cod_confidence ## de2en_de_en_COD.json
original_file_path = f"/home/mshahidul/perplexity_paper/data/extract_keywords_gpt4o_mini/{src}2{dst}_{src}_{dst}.json"
if not os.path.exists(original_file_path):
    print(f"File not found: {original_file_path}")
    exit(1)
with open(original_file_path, "r", encoding="utf-8") as f:
    original_file = json.load(f)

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

print(f"\n--- Token Stats for Reference Translations ---")
print(f"Mean token length: {mean_len:.2f}")
print(f"Median token length: {median_len}")
print(f"95th percentile token length: {p95_len}")
print(f"Max token length: {max_len}")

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

save_path = f"/home/mshahidul/perplexity_paper/model_results/trial_1/{top_k}/{mn}"
os.makedirs(save_path, exist_ok=True)
save_path = f"{save_path}/{src}2{dst}_{txt}_{top_k}_alpaca.json"
if os.path.exists(f"{save_path}"):
    with open(f"{save_path}", "r") as f:
        total_score = json.load(f)
        print(f"Loaded existing keywords, total entries: {len(total_score)}**********************")
else:
    total_score = []

lang_convert = {
    "en": "English",
    "es": "Spanish",
    "fr": "French",
    "de": "German",
    "it": "Italian",
    "pt": "Portuguese",
    "ru": "Russian"
}


for line in track(original_file):
    if line[src] in [dat[src] for dat in total_score]:
        print(f"Skipping as it already exists in the results.")
        continue
    try:
        context = get_uncertain_keyword_chains(src, dst, line["keywords"], top_k, mn)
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
            print(f"Processed {len(total_score)} entries so far...")
            with open(f"{save_path}", "w") as f:
                json.dump(total_score, f, indent=4, ensure_ascii=False)
    except Exception as e:
        print("Error: ", e)
        exit()

with open(f"{save_path}", "w") as f:
    json.dump(total_score, f, indent=4, ensure_ascii=False)


# --- Evaluation Code Starts Here ---
# Metric loading
metric = evaluate.load("sacrebleu")
# Cleaning function
def cleaning(text):
    special_tokens = set([
        "<|im_end|>", "<|im_start|>", "<|endoftext|>", "<|fim_prefix|>", "<|fim_middle|>", "<|fim_suffix|>",
        "<|fim_pad|>", "<|repo_name|>", "<|file_sep|>", "<|system|>", "<|user|>", "<|assistant|>", "<|tool|>",
        "<|/tool|>", "<|finetune_right_pad_id|>", "<|dummy_87|>", "<|eot_id|>", "<|begin_of_text|>",
        "<|end_of_text|>", "<|start_header_id|>", "<|end_header_id|>", "<|reserved_special_token_0|>",
        "<|reserved_special_token_1|>", "<|reserved_special_token_2|>", "<|reserved_special_token_3|>",
        "<|reserved_special_token_4|>", "<|reserved_special_token_5|>"
    ])
    for token in special_tokens:
        text = text.replace(token, "")
    return text.strip()

# Process the generated JSON file
filename = save_path.split("/")[-1]  # e.g., "en2es_finetune_with_context_alpaca.json"
print(f"Processing: {filename}")
parts = filename.split("_")[0]  # e.g., "de2en"
if "2" not in parts:
    print(f"Invalid format: {filename}")
else:
    src_lang = parts.split("2")[0]
    tgt_lang = parts.split("2")[1]

    root = "/home/mshahidul/perplexity_paper/scoreV1"
    sub_root="/home/mshahidul/perplexity_paper/scoreV1/ind_score/"
    ind_score_save = os.path.join(sub_root, filename.replace(".json", "_with_metrics.json"))
    avg_score_save="/home/mshahidul/perplexity_paper/scoreV1/score"
    with open(save_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    full_data = []
    for i, x in enumerate(data):
        try:
            hyp_clean = cleaning(x.get("hypothesis_text", ""))
            ref = x[tgt_lang]
            bleu = metric.compute(predictions=[hyp_clean], references=[[ref]])["score"]
            chrf = sacrebleu.corpus_chrf([hyp_clean], [[ref]], word_order=2).score
            full_data.append({
                "src": x[src_lang],
                "mt": hyp_clean,
                "ref": ref,
                "BLEU": bleu,
                "CHRF++": chrf
            })
        except Exception as e:
            print(f"❌ Error in file {filename}, index {i}: {e}")
            x["BLEU"] = 0
            x["CHRF++"] = 0

    # Save result
    with open(ind_score_save, 'w', encoding='utf-8') as f:
        json.dump(full_data, f, indent=4, ensure_ascii=False)
    
    # Compute and print summary
    avg_bleu = sum(x["BLEU"] for x in full_data) / len(full_data)
    avg_chrf = sum(x["CHRF++"] for x in full_data) / len(full_data)
    summary = {
        "avg_bleu": avg_bleu,
        "avg_chrf++": avg_chrf,
        "translation direction": f"{src_lang}2{tgt_lang}",
        "file": filename,
        "threshold": top_k,
        "inference procedure": inference_proc,
        "finetune": args.finetune,
        "length": len(full_data),
        "model_name": model_name
        # "timestamp": str(datetime.datetime.now())
    }
    if args.finetune == "T":
        summary_file = os.path.join(root, f"all_bleu_chrf++_summaries(with_context_with_finetune).json")
    else:
        summary_file = os.path.join(root, f"all_bleu_chrf++_summaries(with_context_without_finetune).json")


    # Load existing summaries
    if os.path.exists(summary_file):
        with open(summary_file, 'r', encoding='utf-8') as f:
            all_summaries = json.load(f)
    else:
        all_summaries = []

    # Build unique key for this config
    new_key = f"{src_lang}2{tgt_lang}_{inference_proc}_{args.finetune}_{args.top_k}_{mn}"

    updated = False
    replaced = False
    status = "new"

    for i, item in enumerate(all_summaries):
        existing_key = f"{item['translation direction']}_{item['inference procedure']}_{item['finetune']}_{item['threshold']}_{item['model_name']}"
        if existing_key == new_key:
            updated = True
            if (avg_bleu > item["avg_bleu"]) or (avg_chrf > item["avg_chrf++"]):
                all_summaries[i] = summary  # Replace with new summary
                status = "updated"
                replaced = True
            else:
                status = "not_updated"
            break

    if not updated:
        all_summaries.append(summary)
        replaced = True
        status = "new"

    # Add status to the summary dict
    summary["status"] = status

    # Save the updated list
    with open(summary_file, 'w', encoding='utf-8') as f:
        json.dump(all_summaries, f, indent=4, ensure_ascii=False)

    # Feedback
    if status == "updated":
        print(f"✅ Summary updated with better results.")
    elif status == "new":
        print(f"✅ Summary added as a new entry.")
    else:
        print(f"⚠️  No update: existing summary has equal or better scores.")

