from transformers import AutoTokenizer, AutoModelForCausalLM
import torch
from datetime import datetime
import os
import json


results = []

def print_vram():
    if torch.cuda.is_available():
        allocated = torch.cuda.memory_allocated() / 1024**2
        reserved = torch.cuda.memory_reserved() / 1024**2
        total = torch.cuda.get_device_properties(0).total_memory / 1024**2
        print(f"[VRAM] Allocated: {allocated:.2f} MB | Reserved: {reserved:.2f} MB | Total: {total:.2f} MB")
    else:
        print("⚠️ No GPU detected.")

model = AutoModelForCausalLM.from_pretrained("meta-llama/Llama-3.2-1B-Instruct", dtype="auto", device_map="auto")
tokenizer = AutoTokenizer.from_pretrained("meta-llama/Llama-3.2-1B-Instruct")

prompt = "Explain to me Shannon capacity.\n"
input_ids = tokenizer(prompt, return_tensors="pt").to("cuda")
outputs = model.generate(**input_ids, max_new_tokens=200)

generated_tokens = outputs[0, len(input_ids['input_ids'][0]):]
response = tokenizer.decode(generated_tokens, skip_special_tokens=True)
print(f"Llama-3.2-1B-Instruct {response}")
print(f"VRAM: {print_vram()}")
results.append({
    "model": "meta-llama/Llama-3.2-1B-Instruct",
    "prompt": prompt,
    "response": response,
    "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    "vram": print_vram()
})

print("--------------------------------")

model = AutoModelForCausalLM.from_pretrained("AliMaatouk/Llama-3.2-1B-Tele-it", dtype="auto", device_map="auto")
tokenizer = AutoTokenizer.from_pretrained("AliMaatouk/Llama-3.2-1B-Tele-it")

prompt = "Explain to me Shannon capacity.\n"
input_ids = tokenizer(prompt, return_tensors="pt").to("cuda")
outputs = model.generate(**input_ids, max_new_tokens=200)

generated_tokens = outputs[0, len(input_ids['input_ids'][0]):]
response = tokenizer.decode(generated_tokens, skip_special_tokens=True)
print(f"LLama-3-8B-Tele-it: {response}")
results.append({
    "model": "AliMaatouk/Llama-3.2-1B-Tele-it",
    "prompt": prompt,
    "response": response,
    "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    "vram": print_vram()
})

# Lưu kết quả vào file JSON
output_dir = "results"
os.makedirs(output_dir, exist_ok=True)
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
json_filename = os.path.join(output_dir, f"model_responses_{timestamp}.json")
txt_filename = os.path.join(output_dir, f"model_responses_{timestamp}.txt")

# Lưu dạng JSON
with open(json_filename, 'w', encoding='utf-8') as f:
    json.dump(results, f, indent=2, ensure_ascii=False)

# Lưu dạng Text (dễ đọc)
with open(txt_filename, 'w', encoding='utf-8') as f:
    f.write("="*80 + "\n")
    f.write("MODEL RESPONSES COMPARISON\n")
    f.write("="*80 + "\n\n")
    
    for i, result in enumerate(results, 1):
        f.write(f"\n{'='*80}\n")
        f.write(f"MODEL {i}: {result['model']}\n")
        f.write(f"Timestamp: {result['timestamp']}\n")
        f.write(f"{'='*80}\n\n")
        f.write(f"Prompt:\n{result['prompt']}\n\n")
        f.write(f"Response:\n{result['response']}\n\n")
        if result['vram']:
            f.write(f"VRAM Usage:\n")
            f.write(f"  Allocated: {result['vram']['allocated_mb']} MB\n")
            f.write(f"  Reserved: {result['vram']['reserved_mb']} MB\n")
            f.write(f"  Total: {result['vram']['total_mb']} MB\n")
        f.write(f"\n{'-'*80}\n")

print(f"\n{'='*80}")
print(f"✅ Results saved to:")
print(f"  JSON: {json_filename}")
print(f"  Text: {txt_filename}")
print(f"{'='*80}\n")