import os
import json
import torch
from datasets import Dataset
from transformers import (
    Qwen2VLForConditionalGeneration,
    AutoProcessor,
    BitsAndBytesConfig,
    TrainingArguments,
    Trainer
)
from peft import PeftModel, LoraConfig, get_peft_model, prepare_model_for_kbit_training
from qwen_vl_utils import process_vision_info

BASE_MODEL_ID = "Qwen/Qwen2-VL-7B-Instruct"
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASET_PATH = os.path.join(BASE_DIR, "datasets", "borsa_vision_dataset_v2.jsonl")
PREV_LORA_PATH = os.path.join(BASE_DIR, "my_borsa_vision_lora")
OUTPUT_DIR = os.path.join(BASE_DIR, "my_borsa_vision_lora_v2")

print("1/5: v2 TradingView + RSI Veri Seti yükleniyor...")

text_rows = []
img_rows = []

with open(DATASET_PATH, "r", encoding="utf-8") as f:
    for line in f:
        if line.strip():
            item = json.loads(line)
            if item.get("image"):
                img_rows.append(item)
            else:
                text_rows.append(item)

# Half of the 182 new charts (91 items - evenly covers all 14 stocks and 13 periods) + 65 text = 156 samples
selected_data = text_rows + img_rows[::2]
dataset = Dataset.from_list(selected_data)
print(f"Toplam {len(dataset)} eğitim örneği hazırlandı ({len(img_rows[::2])} TradingView+RSI görseli + {len(text_rows)} metin).")

print("2/5: Qwen2-VL-7B Vision modeli 5.8 GB VRAM tavanıyla yükleniyor...")

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_use_double_quant=True
)

base_model = Qwen2VLForConditionalGeneration.from_pretrained(
    BASE_MODEL_ID,
    quantization_config=bnb_config,
    device_map={"": 0},
    dtype=torch.bfloat16
)

min_pixels = 144 * 28 * 28
max_pixels = 180 * 28 * 28
processor = AutoProcessor.from_pretrained(BASE_MODEL_ID, min_pixels=min_pixels, max_pixels=max_pixels)

base_model = prepare_model_for_kbit_training(base_model)

for name, param in base_model.named_parameters():
    if "visual" in name:
        param.requires_grad = False

# Load the existing LoRA weights trained in round 1 and continue training on top of them
if os.path.exists(PREV_LORA_PATH) and os.path.exists(os.path.join(PREV_LORA_PATH, "adapter_config.json")):
    print("1. Tur LoRA ağırlıkları bulundu! Üzerine 2. tur TradingView + RSI eğitimi ekleniyor...")
    model = PeftModel.from_pretrained(base_model, PREV_LORA_PATH, is_trainable=True)
else:
    lora_config = LoraConfig(
        r=8,
        lora_alpha=16,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM"
    )
    model = get_peft_model(base_model, lora_config)

model.print_trainable_parameters()

print("3/5: Görsel ve metin verileri işleniyor...")

def collate_fn(examples):
    texts = []
    images = []

    for ex in examples:
        sys_msg = ex.get("instruction", "Sen uzman bir borsa ve teknik analiz asistanısın.")
        user_txt = ex.get("input", "")
        ans_txt = ex.get("output", "")
        img_path = ex.get("image", None)

        user_content = []
      if img_path:
          full_img_path = img_path if os.path.isabs(img_path) else os.path.join(BASE_DIR, img_path)
          if os.path.exists(full_img_path):
              user_content.append({"type": "image", "image": full_img_path})
        user_content.append({"type": "text", "text": user_txt})

        messages = [
            {"role": "system", "content": [{"type": "text", "text": sys_msg}]},
            {"role": "user", "content": user_content},
            {"role": "assistant", "content": [{"type": "text", "text": ans_txt}]}
        ]

        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
        texts.append(text)

        img_inputs, _ = process_vision_info(messages)
        if img_inputs:
            images.extend(img_inputs)

    batch = processor(
        text=texts,
        images=images if len(images) > 0 else None,
        padding=True,
        truncation=True,
        max_length=1024,
        return_tensors="pt"
    )

    labels = batch["input_ids"].clone()
    labels[labels == processor.tokenizer.pad_token_id] = -100

    image_token_id = processor.tokenizer.convert_tokens_to_ids("<|image_pad|>")
    labels[labels == image_token_id] = -100

    # Compute loss only on assistant response tokens
    assistant_marker = processor.tokenizer.encode("<|im_start|>assistant\n", add_special_tokens=False)
    for i in range(labels.size(0)):
        ids = batch["input_ids"][i].tolist()
        for j in range(len(ids) - len(assistant_marker) + 1):
            if ids[j:j + len(assistant_marker)] == assistant_marker:
                labels[i, :j + len(assistant_marker)] = -100
                break

    batch["labels"] = labels
    return batch

training_args = TrainingArguments(
    output_dir=os.path.join(BASE_DIR, "checkpoints_vision_v2"),
    num_train_epochs=1,
    per_device_train_batch_size=1,
    gradient_accumulation_steps=2,
    learning_rate=1.2e-4,
    bf16=True,
    logging_steps=5,
    save_strategy="no",
    optim="paged_adamw_8bit",
    warmup_steps=3,
    lr_scheduler_type="cosine",
    remove_unused_columns=False,
    report_to="none"
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=dataset,
    data_collator=collate_fn
)

print("4/5: 2. Tur TradingView + RSI Eğitimi Başlıyor (78 Adım)...")
trainer.train()

print("5/5: 2. Tur Uzmanlaştırılmış Vision Model kaydediliyor...")
model.save_pretrained(OUTPUT_DIR)
processor.save_pretrained(OUTPUT_DIR)

print(f"\nTAMAMLANDI! 2. tur eğitim başarıyla tamamlanıp '{OUTPUT_DIR}' klasörüne kaydedildi.")
