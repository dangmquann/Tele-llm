# Tele-LLMs Training Toolkit

This repository provides a streamlined workflow for adapting Meta's Llama 3.2 family to the telecommunications domain. It bundles data loaders, continual pre-training utilities, LoRA fine-tuning scripts, and an evaluation pipeline based on the Tele-Data and Tele-Eval benchmarks released with the **Tele-LLMs** project.

---

## Key Capabilities

- **Continual Pre-Training:** Extend a base model with raw telecommunications corpora using the same hyper-parameters reported in the Tele-LLMs paper.
- **Parameter-Efficient LoRA Fine-Tuning:** Quickly specialize instruction-following behaviour while keeping GPU memory requirements low.
- **Dataset Tooling:** Hardened loaders for local Tele-Data JSONL shards with configurable splits and filtering.
- **Automated Evaluation:** LLM-Eval integration for side-by-side comparison of base and fine-tuned checkpoints under an OpenAI judge.

---

## Repository Structure

```
Tele-LLMs/
├── data/                         # (optional) staging area for custom datasets
├── output/                       # Trainer logs and intermediate checkpoints
├── results/                      # LLM-Eval reports and JSON score dumps
├── save_model/                   # Persisted fine-tuned adapters and tokenizer artifacts
├── sft/
│   ├── config.yml                # Central configuration shared by all training flows
│   ├── continual_pretrain.py     # Full-parameter continual pre-training script
│   ├── lora_train.py             # LoRA fine-tuning entrypoint
│   ├── sft_train.py              # Instruction SFT script (message-formatted datasets)
│   └── TRAINING_GUIDE.md         # Detailed operational guide
├── tele_data_loader.py           # Dataset loader for Tele-Data shards
├── Tele-Data/                    # Local copy of Tele-Data (arxiv, standard, web, wiki)
├── Tele-Eval/                    # Local copy of Tele-Eval benchmark
├── train.sh                      # Convenience wrapper for the three training modes
└── requirements.txt              # Python dependencies
```

---

## Prerequisites

| Requirement              | Notes                                                                 |
|--------------------------|-----------------------------------------------------------------------|
| Python 3.10+             | Project tested on conda env `llm` (Linux, CUDA 12.4)                  |
| PyTorch + CUDA           | GPU with ≥12 GB VRAM recommended                                      |
| Hugging Face Hub token   | Set `huggingface_access_key` in `sft/config.yml` or via environment   |
| WandB account *(optional)* | Set `wandb_access_key`, or disable logging with `use_wandb: false`     |
| Tele-Data & Tele-Eval    | Place JSONL shards under `Tele-Data/` and `Tele-Eval/` (already linked) |

Install dependencies:

```bash
pip install -r requirements.txt
```

Log in to required services (optional but recommended):

```bash
huggingface-cli login
wandb login
```

---

## Configuration

The canonical settings live in `sft/config.yml`. Key fields:

- `model_name`: Hugging Face model identifier (e.g., `meta-llama/Llama-3.2-1B`)
- `tele_data_path`, `tele_data_subset`: Control which Tele-Data subset is used
- `sequence_length`, `target_batch_size_tokens`: Continual pre-training parameters
- `train_batch_size`, `gradient_accumulation_steps`: LoRA fine-tuning batch construction
- `lora.*`: Rank, alpha, dropout, and target modules for LoRA adapters

You can override most options on the command line; see `train.sh` and `TRAINING_GUIDE.md` for additional details.

---

## Training Workflows

### 1. LoRA Fine-Tuning (Instruction Alignment)

Fine-tune Meta Llama 3.2-1B on the Tele-Data **web** subset:

```bash
python sft/lora_train.py \
  --config sft/config.yml \
  --model-name meta-llama/Llama-3.2-1B \
  --tele-data-subset web
```

LoRA adapters and tokenizer assets are saved under `save_model/<RUN_ID>/`. Intermediate checkpoints land in `output/<RUN_ID>/`.

### 2. Continual Pre-Training

Continue pre-training on the Tele-Data **wiki** subset while respecting the paper's hyper-parameters:

```bash
python sft/continual_pretrain.py \
  --config sft/config.yml \
  --tele-data-subset wiki
```

The script automatically computes token-level batch sizes to match the target number of tokens and applies gradient checkpointing plus mixed precision when available.

### 3. Shell Wrapper

Prefer a single command? Use:

```bash
./train.sh lora    meta-llama/Llama-3.2-1B --tele-data-subset web
./train.sh pretrain meta-llama/Llama-3.2-1B --tele-data-subset wiki
```

---

## Evaluation with LLM-Eval

Benchmark the fine-tuned adapter against the base model on Tele-Eval with GPT-4o as an automatic judge:

```bash
python evaluate_llm_eval.py \
  --base-model meta-llama/Llama-3.2-1B \
  --fine-tuned-model save_model/Llama-3.2-1B_save_model_lora_2025-11-06_17-33/ \
  --judge-type openai \
  --judge-model gpt-4o \
  --num-samples 100 \
  --eval-data Tele-Eval/Tele-Eval.jsonl
```

- Reports (`.txt`) and raw scores (`.json`) are stored in `results/`.
- Judge access requires valid OpenAI credentials (see `evaluate_llm_eval.py` documentation).

---

## Tips & Troubleshooting

- **GPU Memory:** The repository defaults to conservative settings for 12 GB GPUs. Increase `train_batch_size` and reduce `gradient_accumulation_steps` as headroom allows.
- **Offline Mode:** If Hugging Face or WandB become unreachable, the scripts fall back to cached artifacts and disable logging gracefully.
- **Data Integrity:** `tele_data_loader.py` filters empty/short samples and concatenates subsets on the fly. Ensure JSONL files are UTF-8 encoded.
- **Monitoring:** Trainer logs stream to `wandb/` and console; enable `WANDB_DISABLED=true` to silence WandB if desired.

---

## References

- **Paper:** [Tele-LLMs: Specialized Large Language Models for Telecommunications](https://arxiv.org/abs/2409.05314)
- **Models:** <https://huggingface.co/collections/AliMaatouk/tele-llms-66de81a0c1e1f09e2a6c78ce>
- **Datasets:** <https://huggingface.co/collections/AliMaatouk/tele-datasets-66df13c2c93721c02f38b8d0>

For step-by-step walkthroughs, see `sft/TRAINING_GUIDE.md`. For experimentation notebooks and exploratory analysis, consult `debug.ipynb`.

Feel free to open issues or pull requests if you identify gaps or optimizations. Happy fine-tuning! 🚀


