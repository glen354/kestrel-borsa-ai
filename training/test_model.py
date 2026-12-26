import os
import torch

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE_MODEL_ID = "deepseek-ai/DeepSeek-R1-Distill-Llama-8B"
LORA_PATH = os.path.join(BASE_DIR, "my_borsa_lora_model")

print("1/3: Ana model (DeepSeek-R1) yükleniyor...")
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_use_double_quant=True
)

tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_ID)
base_model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL_ID,
    quantization_config=bnb_config,
    device_map="auto"
)

print("2/3: Eğittiğin Borsa LoRA Adaptörü yükleniyor...")
model = PeftModel.from_pretrained(base_model, LORA_PATH)

print("3/3: Model hazır! Test başlatılıyor...\n" + "="*50)

def sor_borsa_ai(prompt_text):
    # System prompt strengthened for proper Turkish and clear expression
    formatted_prompt = f"<|im_start|>system\nSen uzman bir borsa ve finans asistanısın. Yanıtlarını düzgün, imla kurallarına uygun, net ve profesyonel bir Türkçe ile ver.<|im_end|>\n<|im_start|>user\n{prompt_text}<|im_end|>\n<|im_start|>assistant\n"
    
    inputs = tokenizer(formatted_prompt, return_tensors="pt").to("cuda")
    
    outputs = model.generate(
        **inputs,
        max_new_tokens=300,
        temperature=0.2,       # Lowered to prevent random word hallucination
        top_p=0.95,
        do_sample=True,
        repetition_penalty=1.15, # Prevents word and letter repetitions
        eos_token_id=tokenizer.eos_token_id
    )
    
    response = tokenizer.decode(outputs[0], skip_special_tokens=False)
    assistant_reply = response.split("<|im_start|>assistant\n")[-1].replace("<|im_end|>", "").strip()
    return assistant_reply

# Test question
soru = "F/K oranı nedir ve borsada nasıl yorumlanır?"
print(f"Soru: {soru}\n")
cevap = sor_borsa_ai(soru)
print(f"Model Cevabı:\n{cevap}")
