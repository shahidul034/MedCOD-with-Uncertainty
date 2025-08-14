import sys
import os
sys.path.append(os.path.abspath('/home/mshahidul/'))
from gpu_selection import _gpu_selection_
_gpu_selection_()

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
def result_func(results_file_path, src="english", dst="spanish", hyp="translated_spanish"):
    print(f"Reading: {results_file_path}")
    with open(results_file_path, 'r', encoding='utf-8') as json_file:
        results_data = json.load(json_file)

    score = {"avg_bleu": 0, "avg_chrf_plus": 0, "avg_comet": 0}
    data = []
    cnt = 0

    for x in results_data:
        try:
            hypothesis = cleaning(x[hyp])
            reference = x[dst]
            x[hyp] = hypothesis  

            bleu_chrf_scores = compute_bleu_chrf(hypothesis, reference)
            score['avg_bleu'] += bleu_chrf_scores['BLEU']
            score['avg_chrf_plus'] += bleu_chrf_scores['CHRF++']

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

    info = os.path.basename(results_file_path)
    model_name = "Qwen2.5-14B-Instruct"
    finetune = "without_finetune" if "without_finetune" in info else "finetune"
    context = "context" if "with_context" in info else "no_context"

    dat = {
        "translation direction": f"{src}2{dst}",
        "model name": model_name,
        "avg_bleu": score['avg_bleu'] / cnt,
        "avg_chrf_plus": score['avg_chrf_plus'] / cnt,
        "avg_comet": score['avg_comet'],
        "total number of data": cnt,
        "finetune": finetune,
        "context": context,
    }
    print(dat)
    # with open(results_file_path.replace(".json", "_with_metrics.json"), 'w', encoding='utf-8') as f:
    #     json.dump(data, f, indent=4, ensure_ascii=False)
    return dat

# Run for your specific file
result_func(
    "/home/mshahidul/wmt_project/paper_review_info/raw_file/Qwen2.5-14B-Instruct_without_finetune_synonyms_gpt4o_diff_lang_alpaca_medline.json",
    src="original_english",
    dst="original_spanish",
    hyp="translated_spanish"
)
