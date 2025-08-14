import sys
import os
from turtle import st
sys.path.append(os.path.abspath('/home/mshahidul/'))
from gpu_selection import _gpu_selection_
import argparse
parser = argparse.ArgumentParser(description="Evaluate translation results and compute metrics.")
parser.add_argument("--path", type=str, required=True, help="Path to the directory containing JSON files.")
parser.add_argument("--cuda", type=str, default=None, help="CUDA device to use (e.g., '0' for GPU 0). If None, auto-select GPU.")
args = parser.parse_args()
if args.cuda==None:
    _gpu_selection_()
else:
    os.environ["CUDA_VISIBLE_DEVICES"] = args.cuda
import evaluate
import json
from comet import download_model, load_from_checkpoint

# Load BLEU and CHRF metrics
metric = evaluate.load("sacrebleu")
chrf = evaluate.load("chrf")

# Download and load COMET model
model_path = download_model("Unbabel/XCOMET-XL")
comet_model = load_from_checkpoint(model_path)

# Remove special tokens
def cleaning(text):
    special_tokens = set([
        "<|im_end|", "<|im_start|>", "<|endoftext|>", "<|fim_prefix|>", "<|fim_middle|>",
        "<|fim_suffix|>", "<|fim_pad|>", "<|repo_name|>", "<|file_sep|>",
        "<|system|>", "<|user|>", "<|assistant|>", "<|tool|>", "<|/tool|>",
        "<|finetune_right_pad_id|>", "<|dummy_87|>", "<|eot_id|>", "<|begin_of_text|>",
        "<|end_of_text|>", "<|start_header_id|>", "<|end_header_id|>", "<|reserved_special_token_0|>",
        "<|reserved_special_token_1|>", "<|reserved_special_token_2|>", "<|reserved_special_token_3|>",
        "<|reserved_special_token_4|>", "<|reserved_special_token_5|>"
    ])
    for token in special_tokens:
        text = text.replace(token, "")
    return text.strip()

# Compute BLEU and CHRF++
def compute_bleu_chrf(hypotheses, references):
    if isinstance(hypotheses, str):
        hypotheses = [hypotheses]
    if isinstance(references, str):
        references = [references]
    bleu_score = metric.compute(predictions=hypotheses, references=[[ref] for ref in references])["score"]
    chrf_score = chrf.compute(predictions=hypotheses, references=references, word_order=2)
    return {"BLEU": bleu_score, "CHRF++": chrf_score['score']}

# Compute COMET score
def compute_comet_score2(data):
    model_output = comet_model.predict(data, batch_size=8, gpus=1)
    return model_output.system_score

# Main result function
def result_func(results_file_path, hyp="hypothesis_text"):
    model_name=results_file_path.split("/")[-2]
    info = os.path.basename(results_file_path).replace(".json", "")
    src = info.split("_")[0].split("2")[0]
    dst = info.split("_")[0].split("2")[1]
    top_k = info.split("_")[-2]
    print(f"Reading: {results_file_path}")
    with open(results_file_path, 'r', encoding='utf-8') as json_file:
        results_data = json.load(json_file)

    score = {"avg_bleu": 0, "avg_chrf_plus_plus": 0, "avg_comet": 0}
    data = []
    cnt = 0

    for x in results_data:
        try:
            hypothesis = cleaning(x[hyp])
            reference = x[dst]
            x[hyp] = hypothesis  

            bleu_chrf_scores = compute_bleu_chrf(hypothesis, reference)
            score['avg_bleu'] += bleu_chrf_scores['BLEU']
            score['avg_chrf_plus_plus'] += bleu_chrf_scores['CHRF++']

            data.append({
                "src": x[src],
                "mt": hypothesis,
                "ref": reference,
                "BLEU": bleu_chrf_scores['BLEU'],
                "CHRF++": bleu_chrf_scores['CHRF++']
            })
            cnt += 1
        except Exception as e:
            print(f"Error processing entry: {e}")

    score['avg_comet'] = compute_comet_score2(data)

    
    # model_name = "Qwen2.5-14B-Instruct"
    finetune = "without_finetune" if "without_finetune" in info else "finetune"
    context = "context" if "with_context" in info else "no_context"

    dat = {
        "translation direction": f"{src}2{dst}",
        "model name": model_name,
        "avg_bleu": score['avg_bleu'] / cnt,
        "avg_chrf_plus_plus": score['avg_chrf_plus_plus'] / cnt,
        "avg_comet": score['avg_comet'],
        "total number of data": cnt,
        "finetune": finetune,
        "context": context,
        "top_k": top_k
    }
    # print(dat)
    # with open(results_file_path.replace(".json", "_with_metrics.json"), 'w', encoding='utf-8') as f:
    #     json.dump(data, f, indent=4, ensure_ascii=False)
    return dat

# Run for your specific file
# check all the folder and subfolders in the path
def check_all_files_in_path(path):
    results = []
    
    import tqdm
    for root, dirs, files in tqdm.tqdm(os.walk(path), desc="Processing files"):
        for file in files:
            if file.endswith(".json"):
                file_path = os.path.join(root, file)
                if "Qwen2.5-14B-Instruct" not in file_path:
                    continue
                result = result_func(file_path)
                results.append(result)
    top_k= results[0]['top_k']           
    output_path="/home/mshahidul/perplexity_paper/scoreV1/score_f_Qwen2.5-14B"
    os.makedirs(output_path, exist_ok=True)
    output_file = os.path.join(output_path, f"results_summary_{top_k}.json")
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=4, ensure_ascii=False)
    print(f"Results saved to {output_file}")

# Run for your specific file

check_all_files_in_path(
    f"{args.path}"
)
