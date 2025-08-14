import json
import os
import argparse
parser = argparse.ArgumentParser(description="Run inference function with given text.")
parser.add_argument("--path", type=str, help="Path to the JSON file")
args = parser.parse_args()
path = args.path
finetune= "without_finetune" if "without_finetune" in path else "finetune"
model_name=path.split("/")[-2]
info = os.path.basename(path).replace(".json", "")
src = info.split("_")[0].split("2")[0]
dst = info.split("_")[0].split("2")[1]
top_k = info.split("_")[-2]

print("="*50)
print(f"🍀 Model Name: {model_name}")
print(f"🍀 Source Language: {src}")
print(f"🍀 Destination Language: {dst}")
print(f"🍀 Top K: {top_k}")
print(f"🍀 Finetune: {finetune}")
print("="*50)
with open(path, 'r', encoding='utf-8') as f:
    data = json.load(f)
def generate_main_prompt(source_language, target_language, source_text, llm_translation_output, reference_translation):
    return f'''
    Input:

    Source Language: {source_language}
    Target Language: {target_language}

    Source Text:
    {source_text}

    System Generated Translation:
    {llm_translation_output}

    Human Reference Translation:
    {reference_translation}

    Output:
    '''

from openai import OpenAI  # Assuming OpenAI API is set up
import json
client = OpenAI(api_key=json.load(open('/home/mshahidul/api.json', 'r'))['openai_api_key'])

def evaluation(prompt,main_prompt):
    response = client.chat.completions.create(
            model="gpt-4.1-mini",
            messages=[
                {"role": "system", "content": f"{prompt}"},
                    {"role": "user", "content": f"{main_prompt}"}],
            temperature=0.5
        )
    ans=(response.choices[0].message.content)
    return ans


with open('/home/mshahidul/perplexity_paper/code/evaluation/prompts.json', 'r', encoding='utf-8') as f:
    prompts = json.load(f)

lang_convert = {
    "en": "English",
    "es": "Spanish",
    "fr": "French",
    "de": "German",
    "it": "Italian",
    "pt": "Portuguese",
    "ru": "Russian"
}
save_path=f"/home/mshahidul/perplexity_paper/evaluation_results/gpt41-mini/{model_name}/{top_k}"
os.makedirs(save_path, exist_ok=True)
save_file=os.path.join(save_path, f"{src}2{dst}_top_{top_k}_{finetune}.json")
if os.path.exists(save_file):
    with open(save_file, 'r', encoding='utf-8') as f:
        results = json.load(f)
else:
    results = []
import tqdm
for item in tqdm.tqdm(data, desc=f"{src}2{dst}_top_{top_k}_{finetune}"):
    if item[src] in [d[src] for d in results]:
        print(f"Skipping as it already exists in results.")
        continue
    try:
        main_prompt = generate_main_prompt(
            source_language=lang_convert.get(src, src),
            target_language=lang_convert.get(dst, dst),
            source_text=item[src],
            llm_translation_output=item['hypothesis_text'],
            reference_translation=item[dst])
        ans1=evaluation(prompts['prompt1'], main_prompt)
        ans2=evaluation(prompts['prompt2'], main_prompt)
        results.append({
            "model": model_name,
            "translation_direction": f"{src} to {dst}",
            "top_k": top_k,
            f"{src}": item[src],
            "hypothesis_text": item['hypothesis_text'],
            f"{dst}": item[dst],
            "evaluation1": ans1,
            "evaluation2": ans2
        })
        if len(results) % 5 == 0:
            with open(save_file, 'w', encoding='utf-8') as f:
                json.dump(results, f, ensure_ascii=False, indent=4)
            print(f"🎯🎯🎯 Saved {len(results)}")
    except Exception as e:
        print(f"❌❌❌: {e}")
        continue
        
with open(save_file, 'w', encoding='utf-8') as f:
    json.dump(results, f, ensure_ascii=False, indent=4)
    if len(results) == 50:
        print(f"✅✅✅ Successfully saved {len(results)} evaluations to {save_file}")
    else:
        print(f"⚠️⚠️⚠️ Warning: Only {len(results)} evaluations saved, expected 50.")