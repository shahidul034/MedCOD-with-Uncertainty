import sys
import os
import json
import argparse
sys.path.append(os.path.abspath('/home/mshahidul/'))
from gpu_selection import _gpu_selection_
parser = argparse.ArgumentParser(description="Training...")
parser.add_argument("--model_name", type=str, help="model name")
parser.add_argument("--src", type=str, help="src language")
parser.add_argument("--dst", type=str, help="dst language")
parser.add_argument("--cuda", type=str, default=None, help="CUDA device id")
args = parser.parse_args()
cuda=args.cuda

if cuda is None:
    _gpu_selection_()
else:
    os.environ["CUDA_VISIBLE_DEVICES"] = cuda

lang_convert={
    "en": "English",
    "es": "Spanish",
    "pt": "Portuguese",
    "fr": "French",
    "de": "German",
    "it": "Italian",
    "ru": "Russian"
}

model_name = args.model_name
mn=model_name.split("/")[1]
lang_pair = "_".join(sorted([args.src, args.dst]))
with open(f"/home/mshahidul/wmt_project/training_dataV2/{lang_pair}.json") as f:
    data = json.load(f)
print("*"*50)
print(f"Model Name: {model_name}")
print(f"Language Pair: {lang_pair}")
print(f"Number of Samples: {len(data)}")
print(f"Source Language: {lang_convert[args.src]}")
print(f"Destination Language: {lang_convert[args.dst]}")
print("*"*50)
from datasets import Dataset
dataset = Dataset.from_list(data)
from unsloth import FastLanguageModel
import torch
max_seq_length = 4092 # Choose any! We auto support RoPE Scaling internally!
dtype = None # None for auto detection. Float16 for Tesla T4, V100, Bfloat16 for Ampere+

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name = model_name,
    max_seq_length = max_seq_length,
    dtype = dtype,
    load_in_4bit = True,
)

model = FastLanguageModel.get_peft_model(
    model,
    r = 16, # Choose any number > 0 ! Suggested 8, 16, 32, 64, 128
    target_modules = ["q_proj", "k_proj", "v_proj", "o_proj",
                      "gate_proj", "up_proj", "down_proj",],
    lora_alpha = 16,
    lora_dropout = 0, # Supports any, but = 0 is optimized
    bias = "none",    # Supports any, but = "none" is optimized
    # [NEW] "unsloth" uses 30% less VRAM, fits 2x larger batch sizes!
    use_gradient_checkpointing = "unsloth", # True or "unsloth" for very long context
    random_state = 3407,
    use_rslora = False,  # We support rank stabilized LoRA
    loftq_config = None, # And LoftQ
)
alpaca_prompt = """Below is an instruction that describes a task, paired with an input that provides further context. Write a response that appropriately completes the request.

### Instruction:
{}

### Input:
{}

### Response:
{}"""

EOS_TOKEN = tokenizer.eos_token # Must add EOS_TOKEN
def formatting_prompts_func(examples):
    instructions = f"Translate the input into {lang_convert[args.src]} language to {lang_convert[args.dst]} language:"
    inputs       = examples[args.src]
    outputs      = examples[args.dst]
    texts = []
    for input, output in zip( inputs, outputs):
        # Must add EOS_TOKEN, otherwise your generation will go on forever!
        text = alpaca_prompt.format(instructions, input, output) + EOS_TOKEN
        texts.append(text)
    return { "text" : texts, }
pass

from datasets import load_dataset
dataset = dataset.map(formatting_prompts_func, batched = True,)
from trl import SFTTrainer
from transformers import TrainingArguments
from unsloth import is_bfloat16_supported

trainer = SFTTrainer(
    model = model,
    tokenizer = tokenizer,
    train_dataset = dataset,
    dataset_text_field = "text",
    max_seq_length = max_seq_length,
    dataset_num_proc = 20,
    packing = False, # Can make training 5x faster for short sequences.
    args = TrainingArguments(
        per_device_train_batch_size = 4,
        gradient_accumulation_steps = 2,
        warmup_steps = 5,
        num_train_epochs = 1, # Set this for 1 full training run.
        max_steps = 60,
        learning_rate = 2e-4,
        fp16 = not is_bfloat16_supported(),
        bf16 = is_bfloat16_supported(),
        logging_steps = 1,
        optim = "adamw_8bit",
        weight_decay = 0.01,
        lr_scheduler_type = "linear",
        seed = 3407,
        output_dir = "outputs",
        report_to = "none", # Use this for WandB etc
    ),
)
trainer_stats = trainer.train()
# save_folder= f"/home/mshahidul/project2/models/{mn}_{args.src}-{args.dst}_alpaca"
# model.save_pretrained(save_folder)  
# tokenizer.save_pretrained(save_folder)
# push in huggingface and my username is shahidul034
model.push_to_hub(f"{mn}_{args.src}-{args.dst}_alpaca")
tokenizer.push_to_hub(f"{mn}_{args.src}-{args.dst}_alpaca")
print(f"Model pushed to Hugging Face Hub: {mn}_{args.src}-{args.dst}_alpaca")


