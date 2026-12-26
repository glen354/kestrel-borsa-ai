import os
import torch

# 0. Offline Mode and VRAM Fragmentation Prevention
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, TrainingArguments
from datasets import load_dataset
from peft import LoraConfig
from trl import SFTTrainer

MODEL_ID = "deepseek-ai/DeepSeek-R1-Distill-Llama-8B"
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASET_PATH = os.path.join(BASE_DIR, "datasets", "borsa_dataset.jsonl")

# 1. 4-bit Quantization Setup
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_use_double_quant=True
)

print("1/5: Model ve Tokenizer yükleniyor...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
tokenizer.pad_token = tokenizer.eos_token

# Safe VRAM Limit: 7200MB (Model stays on GPU, does not spill to CPU or freeze the system)
max_memory = {0: "7200MB", "cpu": "16GB"}

model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    quantization_config=bnb_config,
    device_map="auto",
    max_memory=max_memory
)

# 2. LoRA Settings
peft_config = LoraConfig(
    r=16,
    lora_alpha=32,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM"
)

# 3. Dataset Loading
print("2/5: Borsa veri seti yükleniyor...")
dataset = load_dataset("json", data_files=DATASET_PATH)

def format_prompts(example):
    instruction = example.get("instruction", "")
    user_input = example.get("input", "")
    output = example.get("output", "")
    return f"<|im_start|>system\n{instruction}<|im_end|>\n<|im_start|>user\n{user_input}<|im_end|>\n<|im_start|>assistant\n{output}<|im_end|>"

# 4. Balanced Training Parameters
training_args = TrainingArguments(
    output_dir=os.path.join(BASE_DIR, "borsa_deepseek_qlora"),
    per_device_train_batch_size=1,
    gradient_accumulation_steps=2,
    learning_rate=2e-4,
    logging_steps=1,
    num_train_epochs=3,
    bf16=True,
    save_strategy="epoch",
    optim="paged_adamw_8bit"  # Safe optimizer that pages to RAM if memory gets tight
)

# 5. Trainer
trainer = SFTTrainer(
    model=model,
    train_dataset=dataset["train"],
    peft_config=peft_config,
    formatting_func=format_prompts,
    args=training_args,
)

print("3/5: QLoRA Eğitimi Başlıyor (Dengeli Mod)...")
trainer.train()

# 6. Saving
print("4/5: Model kaydediliyor...")
trainer.model.save_pretrained(os.path.join(BASE_DIR, "my_borsa_lora_model"))
tokenizer.save_pretrained(os.path.join(BASE_DIR, "my_borsa_lora_model"))

print("5/5: İŞLEM TAMAMLANDI! Model 'my_borsa_lora_model' klasörüne kaydedildi.")
