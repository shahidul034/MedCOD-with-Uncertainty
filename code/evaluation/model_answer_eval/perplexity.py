###########################
import os
def gpu_info():
    dat=[]
    import subprocess
    out = subprocess.run(["nvidia-smi"], capture_output=True, text=True).stdout
    out2 = out.split("\n")[8:]
    splitter = out2[3]
    out3 = "\n".join(out2).split(splitter)[:-1]

    # Check GPU usage
    for idx,x in enumerate(out3):
        gpu = ((x.split("|"))[1].replace("Off", ""))
        t = ((x.split("|"))[6].replace("Off", "").replace("MiB", "").split("/"))
        ans = (int(t[0]) / int(t[1])) * 100
            # print(f"{gpu[:-5]}--->   GPU is idle ({ans:.2f}%)")
        dat.append({
                "gpu_id": idx,
                "gpu": ((gpu[:-5])[6:]).strip(),
                "usage": f"{ans:.2f}"
            })
    return dat
gpu_info_ans = gpu_info()
flag=0
for gpu in gpu_info_ans:
    if float(gpu['usage'])<10:
        empty_gpu = gpu['gpu_id']
        flag=1
        break
if flag==0:
    print("No empty GPU found, please check your GPU usage.")
    exit(1)
else:
    print(f"Using GPU {empty_gpu} for processing.")

os.environ["CUDA_VISIBLE_DEVICES"] = str(empty_gpu)

###########################

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
bad_keywords=set()
# ========== Model Config ==========
model_name = "Qwen/Qwen2.5-14B"  # or "bigscience/bloom-560m" for multilingual support
device = "cuda" if torch.cuda.is_available() else "cpu"

# Load tokenizer
tokenizer = AutoTokenizer.from_pretrained(model_name)

# Set 4-bit quantization config
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type="nf4",  # Best trade-off between performance and efficiency
    bnb_4bit_compute_dtype=torch.bfloat16  # Use bfloat16 for better performance on newer GPUs
)

# Load model with 4-bit quantization
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    quantization_config=bnb_config,
    device_map="auto"  # Automatically assign to available GPU(s)
)

# Optional: print model dtype and device
print(f"Model loaded on: {model.device} with dtype: {next(model.parameters()).dtype}")
template_text = (
    '{full_text}\n'
    "In this article, the {lang2_t} translation of the {lang1_t} term '{lang1}' is '{lang2}'."
)
# ========== Compute token-level perplexity for term spans ==========
def compute_span_perplexity(full_sentence, term1, term2):
    inputs = tokenizer(full_sentence, return_tensors="pt").to(device)
    input_ids = inputs["input_ids"][0]
    with torch.no_grad():
        outputs = model(**inputs, labels=inputs["input_ids"])
        logits = outputs.logits[0]
        shift_logits = logits[:-1]
        shift_labels = input_ids[1:]

        # Decode token list to find span token indices
        eng_tokens = tokenizer(term1, add_special_tokens=False)["input_ids"]
        spa_tokens = tokenizer(term2, add_special_tokens=False)["input_ids"]

        full_token_ids = input_ids.tolist()
        eng_start = find_sublist_start(full_token_ids, eng_tokens)
        spa_start = find_sublist_start(full_token_ids, spa_tokens)

        target_indices = []
        f1=0
        f2=0
        if eng_start is not None:
            f1=1
            target_indices += list(range(eng_start + 1, eng_start + 1 + len(eng_tokens)))  # +1 for shifted input
        if spa_start is not None:
            f2=1
            target_indices += list(range(spa_start + 1, spa_start + 1 + len(spa_tokens)))  # +1 for shifted input
        # print(f"eng_start: {eng_start}, spa_start: {spa_start}, f1: {f1}, f2: {f2}")
        losses = torch.nn.functional.cross_entropy(
            shift_logits, shift_labels, reduction='none'
        )
        if any(i >= len(losses) for i in target_indices):
            bad_keywords.add(term1)
            print(f"❌ Out of bounds! Skipping keyword: {term1}, indices: {target_indices}, loss len: {len(losses)}")
            return None  # Or some sentinel value


        selected_losses = losses[target_indices]
        avg_loss = selected_losses.mean()
        print("avg loss: ",avg_loss)
        return torch.exp(avg_loss).item()

# ========== Helper: Find sublist starting index ==========
def find_sublist_start(full_list, sublist):
    for i in range(len(full_list) - len(sublist) + 1):
        if full_list[i:i + len(sublist)] == sublist:
            return i
    return None  # Not found

import json
src_lang="en"
def full_lang(lang):
    if lang == "en":
        target_language = "English"
    elif lang == "es":
        target_language = "Spanish"
    elif lang == "fr":
        target_language = "French"
    elif lang == "de":
        target_language = "German"
    elif lang == "pt":
        target_language = "Portuguese"
    return target_language

import json
translated_keywords_dict={}
translated_keywords_path = "/home/mshahidul/multisum/model_testing/translated_keywords/translated_keywords_en.json"
with open(translated_keywords_path, "r", encoding="utf-8") as f:
    translated_keywords = json.load(f)
for keyword_item in translated_keywords:
    translated_keywords_dict[keyword_item['keyword']] = keyword_item['translations']

json_path = f"/home/mshahidul/multisum/model_testing/CODv2/multiclinsum_gs_train_{src_lang}_with_keywords(100)_COD.json"
output_json_path = f"/home/mshahidul/multisum/model_testing/keyword_perplexity_qwen/multiclinsum_gs_train_{src_lang}_with_keywords(100)_perplexity.json"

bad_keywords_path = "/home/mshahidul/multisum/model_testing/keyword_perplexity_qwen/bad_keywords.json"

# Load previously known bad keywords
if os.path.exists(bad_keywords_path):
    with open(bad_keywords_path, "r", encoding="utf-8") as f_bad:
        bad_keywords = set(json.load(f_bad))
else:
    bad_keywords = set()


with open(json_path, "r", encoding="utf-8") as f_in:
    data_en = json.load(f_in)
output=[]
for item in data_en:
    keywords = item["keywords"]
    keywords_perplexity={}
    for keyword in keywords:
        perplex={}
        if translated_keywords_dict.get(keyword):
            translations = translated_keywords_dict[keyword]
            for _lang, translation in translations.items():
                lang1=keyword
                lang2=translation['direct']
                sentence = template_text.format(full_text=item['fulltext'],lang1=lang1, lang2=lang2, lang1_t=full_lang(_lang), lang2_t=full_lang(src_lang))
                # with open("/home/mshahidul/multisum/model_testing/log/debug_sentence.txt", "a", encoding="utf-8") as f_debug:
                #     f_debug.write(f"Keyword: {keyword}, Lang1: {lang1}, Lang2: {lang2}\n")
                #     f_debug.write(f"Sentence: {sentence}\n\n")
                #     f_debug.write("-----------------------------------------------------\n\n\n")
                #     f_debug.flush()
                # print(sentence)
                # assert False
                
                ppl = compute_span_perplexity(sentence, lang1, lang2)
                if ppl is None:
                    continue
                perplex[_lang] = {
                    "trans":lang2,
                    "ppl": ppl
                }
            keywords_perplexity[keyword] = perplex
        
    output.append({
        **item,
        "keywords_perplexity": keywords_perplexity
    })
    if len(output) % 10 == 0:
        print(f"Processed {len(output)} entries so far...")
        with open(output_json_path, "w", encoding="utf-8") as f_out:
            json.dump(output, f_out, indent=4, ensure_ascii=False)
        # assert False  # For debugging, remove in production

with open(output_json_path, "w", encoding="utf-8") as f_out:
    json.dump(output, f_out, indent=4, ensure_ascii=False)
# Save bad keywords
with open(bad_keywords_path, "w", encoding="utf-8") as f_bad:
    json.dump(list(bad_keywords), f_bad, indent=4, ensure_ascii=False)
# ratio bad keywords
bad_ratio = len(bad_keywords) / len(translated_keywords_dict) * 100
print(f"Bad keywords ratio: {bad_ratio:.2f}%") 
                    
        