# Hướng dẫn Training Tele-LLMs

Có 3 script training chính:
1. **`continual_pretrain.py`** - Continual pretraining với Tele-Data
2. **`sft_train.py`** - Supervised Fine-Tuning (full fine-tuning)
3. **`lora_train.py`** - LoRA Fine-Tuning (parameter-efficient)

## Cách sử dụng

### 1. Continual Pretraining

Chạy script `continual_pretrain.py` để tiếp tục pretrain model trên Tele-Data:

```bash
# Với config mặc định
python sft/continual_pretrain.py --config sft/config.yml

# Với subset cụ thể
python sft/continual_pretrain.py --config sft/config.yml --tele-data-subset wiki

# Với model cụ thể
python sft/continual_pretrain.py --config sft/config.yml --model-name meta-llama/Llama-3.2-1B

# Dry run
python sft/continual_pretrain.py --config sft/config.yml --dry-run
```

### 2. Supervised Fine-Tuning (Full Fine-Tuning)

Chạy script `sft_train.py` để fine-tune toàn bộ model:

```bash
# Với config mặc định
python sft/sft_train.py --config sft/config.yml

# Với model cụ thể
python sft/sft_train.py --config sft/config.yml --model-name meta-llama/Llama-3.2-1B

# Dry run
python sft/sft_train.py --config sft/config.yml --dry-run
```

### 3. LoRA Fine-Tuning (Parameter-Efficient)

Chạy script `lora_train.py` để fine-tune với LoRA (tiết kiệm memory):

```bash
# Với config mặc định
python sft/lora_train.py --config sft/config.yml

# Với model cụ thể
python sft/lora_train.py --config sft/config.yml --model-name meta-llama/Llama-3.2-1B

# Dry run
python sft/lora_train.py --config sft/config.yml --dry-run
```

### 4. Sử dụng Shell Script

```bash
# Pretraining mode
./train.sh pretrain

# Pretraining với model và subset cụ thể
./train.sh pretrain meta-llama/Llama-3.2-1B --tele-data-subset wiki

# SFT mode
./train.sh sft meta-llama/Llama-3.2-1B

# LoRA mode
./train.sh lora meta-llama/Llama-3.2-1B

# Dry run
./train.sh lora meta-llama/Llama-3.2-1B --dry-run
```

## Command Line Arguments

### Continual Pretraining (`continual_pretrain.py`)

| Argument | Type | Description |
|----------|------|-------------|
| `--config` | str | Path to config YAML file (default: `config.yml`) |
| `--model-name` | str | Model name từ HuggingFace (overrides config) |
| `--tele-data-path` | str | Path to Tele-Data directory (overrides config) |
| `--tele-data-subset` | str | Tele-Data subset: `full`, `arxiv`, `standard`, `web`, `wiki` |
| `--dry-run` | flag | Dry run mode: load và kiểm tra nhưng không train |

### SFT và LoRA (`sft_train.py`, `lora_train.py`)

| Argument | Type | Description |
|----------|------|-------------|
| `--config` | str | Path to config YAML file (default: `config.yml`) |
| `--model-name` | str | Model name từ HuggingFace (overrides config) |
| `--dry-run` | flag | Dry run mode: load và kiểm tra nhưng không train |

## Pretraining Mode (Continual Pretraining)

Pretraining mode sử dụng Tele-Data để tiếp tục pretrain model.

### Yêu cầu Config:

```yaml
training_mode: pretrain
tele_data_path: Tele-Data/
tele_data_subset: full  # hoặc arxiv, standard, web, wiki
train_data_percentage: 0.2  # 20% cho training
val_percentage_of_train: 0.1  # 10% của training subset cho validation
sequence_length: 8192
target_batch_size_tokens: 4000000  # 4M tokens
```

### Hyperparameters (theo paper):

- **Batch size**: 4M tokens (tự động tính từ sequence length)
- **Sequence length**: 8192 tokens
- **Learning rate**: 
  - LLaMA: 1e-5
  - Gemma: 2e-5
- **Optimizer**: AdamW với weight decay 0.1
- **LR scheduler**: Cosine (giảm xuống 10% của max LR)
- **Warmup**: 10% của epoch
- **Max gradient norm**: 1.0
- **Mixed precision**: bf16 (nếu supported), else fp16

### Dataset Split:

- **20%** của Tele-Data cho training
- **10%** của training subset (tức **2%** của tổng) cho validation

## SFT Mode (Instruction Learning)

SFT mode sử dụng dataset với message format (system/user/assistant).

### Yêu cầu Config:

```yaml
training_mode: sft
data_path_train: data/sft-train-2k
data_path_eval: data/sft-eval-2k
dataset_text_field: text
max_seq_length: 2048
```

### Dataset Format:

Dataset phải có field `message` với format:

```json
{
  "message": [
    {"role": "system", "content": "..."},
    {"role": "user", "content": "..."},
    {"role": "assistant", "content": "..."}
  ]
}
```

## LoRA Mode (Parameter-Efficient Fine-Tuning)

LoRA mode sử dụng Low-Rank Adaptation để fine-tune model với ít parameters hơn, tiết kiệm memory và thời gian training.

### Yêu cầu Config:

```yaml
training_mode: sft  # LoRA vẫn dùng SFT dataset format
data_path_train: data/sft-train-2k
data_path_eval: data/sft-eval-2k
dataset_text_field: text
max_seq_length: 2048

# LoRA-specific hyperparameters
lora:
  r: 64  # LoRA rank
  lora_alpha: 32  # LoRA alpha scaling parameter
  lora_dropout: 0.1  # LoRA dropout rate
  bias: none  # Bias type: 'none', 'all', or 'lora_only'
  target_modules: null  # Auto-detect if null
  modules_to_save: null  # Additional modules to train
```

### LoRA Configuration:

- **Rank (r)**: 64 - Số chiều của low-rank matrices
- **Alpha**: 32 - Scaling parameter (thường = r/2)
- **Dropout**: 0.1 - Dropout rate cho LoRA layers
- **Target modules**: Tự động detect dựa trên model architecture
  - LLaMA: `['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj']`
  - Gemma: Tương tự LLaMA
  - Phi: `['q_proj', 'k_proj', 'v_proj', 'dense']`

### Ưu điểm của LoRA:

- **Tiết kiệm memory**: Chỉ train ~1-5% parameters
- **Training nhanh hơn**: Ít gradients cần compute
- **Dễ deploy**: Chỉ cần save/load LoRA adapters
- **Có thể combine**: Có thể combine nhiều LoRA adapters

### Output:

- **LoRA adapters**: `save_model/{model_name}_save_model_lora_{timestamp}/lora_adapters/`
- **Full model**: `save_model/{model_name}_save_model_lora_{timestamp}/`

## Output

### Pretraining Mode:
- **Output path**: `output/{model_name}_output_pretrain_{timestamp}/`
- **Save path**: `save_model/{model_name}_save_model_pretrain_{timestamp}/`

### SFT Mode:
- **Output path**: `output/{model_name}_output_edu_{timestamp}/`
- **Save path**: `save_model/{model_name}_save_model_sft_{timestamp}/`

### LoRA Mode:
- **Output path**: `output/{model_name}_output_lora_{timestamp}/`
- **Save path**: `save_model/{model_name}_save_model_lora_{timestamp}/`
- **LoRA adapters**: `save_model/{model_name}_save_model_lora_{timestamp}/lora_adapters/`

## Ví dụ đầy đủ

### Pretraining trên Tele-Data wiki subset:

```bash
python sft/continual_pretrain.py \
    --config sft/config.yml \
    --model-name meta-llama/Llama-3.2-1B \
    --tele-data-subset wiki
```

### SFT Full Fine-Tuning:

```bash
python sft/sft_train.py \
    --config sft/config.yml \
    --model-name meta-llama/Llama-3.2-1B
```

### LoRA Fine-Tuning:

```bash
python sft/lora_train.py \
    --config sft/config.yml \
    --model-name meta-llama/Llama-3.2-1B
```

### Dry run để kiểm tra:

```bash
python sft/lora_train.py --config sft/config.yml --dry-run
```

## Troubleshooting

1. **Import error**: Đảm bảo `tele_data_loader.py` nằm trong cùng thư mục hoặc PYTHONPATH
2. **Config not found**: Chạy script từ thư mục root hoặc chỉ định đầy đủ path đến config
3. **GPU out of memory**: 
   - Pretraining: Giảm `target_batch_size_tokens` hoặc `sequence_length` trong config
   - SFT/LoRA: Giảm `train_batch_size` hoặc tăng `gradient_accumulation_steps`
   - LoRA: Sử dụng LoRA thay vì full fine-tuning để tiết kiệm memory
4. **Data loading error**: Kiểm tra `tele_data_path` và `tele_data_subset` trong config
5. **PEFT not found**: Cài đặt `pip install peft`

## Notes

### Pretraining:
- Script tự động detect learning rate dựa trên model name (LLaMA vs Gemma)
- Batch size được tính tự động để đạt target tokens
- Warmup steps được tính tự động (10% của epoch)

### LoRA:
- LoRA adapters được save riêng biệt, có thể load sau để combine với base model
- Chỉ train ~1-5% parameters so với full fine-tuning
- Memory usage giảm đáng kể so với full fine-tuning
- Training time nhanh hơn do ít parameters cần update

### General:
- Model và tokenizer được save sau khi training hoàn tất
- Wandb logging được enable mặc định (có thể disable trong config)





