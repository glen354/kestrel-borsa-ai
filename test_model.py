import os
import torch

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel

BASE_MODEL_ID = "deepseek-ai/DeepSeek-R1-Distill-Llama-8B"
LORA_PATH = "./my_borsa_lora_model"

print("1/3: Ana model (DeepSeek-R1) yükleniyor...")
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_use_double_quant=True
)

tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_ID)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
base_model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL_ID,
    quantization_config=bnb_config,
    device_map="auto"
)

print("2/3: Eğittiğin Borsa LoRA Adaptörü yükleniyor...")
model = PeftModel.from_pretrained(base_model, LORA_PATH)

print("3/3: Model hazır! Test başlatılıyor...\n" + "="*50)

def sor_borsa_ai(prompt_text):
    # Düzgün Türkçe ve net anlatım için sistem talimatı güçlendirildi
    formatted_prompt = f"<|im_start|>system\nSen uzman bir borsa ve finans asistanısın. Yanıtlarını düzgün, imla kurallarına uygun, net ve profesyonel bir Türkçe ile ver.<|im_end|>\n<|im_start|>user\n{prompt_text}<|im_end|>\n<|im_start|>assistant\n"
    
    inputs = tokenizer(formatted_prompt, return_tensors="pt").to("cuda")
    
    outputs = model.generate(
        **inputs,
        max_new_tokens=300,
        temperature=0.2,       # Rastgele kelime uydurmayı engellemek için düşürüldü
        top_p=0.95,
        do_sample=True,
        repetition_penalty=1.15, # Kelime ve harf tekrarlarını engeller
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.pad_token_id
    )
    
    response = tokenizer.decode(outputs[0], skip_special_tokens=False)
    assistant_reply = response.split("<|im_start|>assistant\n")[-1].replace("<|im_end|>", "").strip()
    return assistant_reply

# Test sorusu
soru = "F/K oranı nedir ve borsada nasıl yorumlanır?"
print(f"Soru: {soru}\n")
cevap = sor_borsa_ai(soru)
print(f"Model Cevabı:\n{cevap}")
