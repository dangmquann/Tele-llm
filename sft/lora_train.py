import os
import sys
import argparse
from datetime import datetime
from multiprocessing import cpu_count
from typing import Dict, Any, Tuple

# Add parent directory to path
script_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(script_dir)
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

import torch
import wandb
from datasets import load_dataset, Dataset
from transformers import AutoTokenizer, TrainingArguments
from peft import LoraConfig, get_peft_model, TaskType
from trl import SFTConfig, SFTTrainer

from utils import (
    load_config,
    setup_authentication,
    load_model_and_tokenizer,
    print_gpu_info,
    print_dataset_samples,
    generate_paths,
    RANDOM_SEED
)

# Import Tele-Data loader
from tele_data_loader import load_tele_data


def filter_valid_content(example: Dict, min_length: int = 10) -> bool:
    """Filter examples that have valid content.
    
    Args:
        example: Dataset example containing content field
        min_length: Minimum content length in characters
        
    Returns:
        True if content is valid and long enough, False otherwise
    """
    content = example.get("content")
    if content is None:
        return False
    
    if not isinstance(content, str):
        return False
    
    trimmed_content = content.strip()
    if len(trimmed_content) < min_length:
        return False
    
    return True


def prepare_text(example: Dict) -> Dict:
    """Prepare text field from content for training.
    
    Args:
        example: Dataset example containing content field
        
    Returns:
        Example with added 'text' field containing raw content
        
    Raises:
        ValueError: If content field is missing or None
    """
    content = example.get("content")
    if content is None:
        raise ValueError("Content field is missing or None")
    
    if not isinstance(content, str):
        raise ValueError(f"Content must be a string, got {type(content)}")
    
    example["text"] = content.strip()
    return example


def prepare_datasets(config: Dict[str, Any], tokenizer: AutoTokenizer) -> Tuple[Dataset, Dataset]:
    """Load and prepare training and evaluation datasets from Tele-Data.
    
    Uses the same data loading approach as continual_pretrain.py.
    
    Args:
        config: Configuration dictionary containing dataset paths
        tokenizer: Tokenizer instance (kept for compatibility)
        
    Returns:
        Tuple of (train_dataset, eval_dataset)
    """
    tele_data_path = config.get('tele_data_path', 'Tele-Data/')
    tele_data_subset = config.get('tele_data_subset', 'full')
    train_data_percentage = config.get('train_data_percentage', 0.2)
    val_percentage_of_train = config.get('val_percentage_of_train', 0.1)
    
    print(f"Loading Tele-Data from {tele_data_path}, subset: {tele_data_subset}")
    
    # Load full Tele-Data dataset
    full_dataset = load_tele_data(
        root_path=tele_data_path,
        subset=tele_data_subset,
        streaming=False,
        repo_id=None,
        repo_subdir=None
    )
    
    print(f"Loaded full dataset with {len(full_dataset)} examples")
    
    # Filter valid content
    full_dataset = full_dataset.filter(
        filter_valid_content,
        desc="Filtering valid content"
    )
    
    print(f"After filtering: {len(full_dataset)} examples")
    
    # Split dataset: percentage for training, rest unused
    # From training subset, take percentage for validation
    dataset_size = len(full_dataset)
    train_size = int(dataset_size * train_data_percentage)
    val_size = int(train_size * val_percentage_of_train)
    
    # Create train/val split
    train_indices = list(range(train_size))
    val_indices = list(range(train_size, train_size + val_size))
    
    # Select train and validation subsets
    train_dataset = full_dataset.select(train_indices)
    eval_dataset = full_dataset.select(val_indices) if val_size > 0 else full_dataset.select(train_indices[:min(100, train_size)])
    
    print(f"Train dataset size: {len(train_dataset)}")
    print(f"Validation dataset size: {len(eval_dataset)}")
    
    # Apply text preparation (extract content field)
    column_names = list(train_dataset.features)
    
    train_dataset = train_dataset.map(
        prepare_text,
        num_proc=cpu_count(),
        remove_columns=column_names,
        desc="Preparing text for training dataset"
    )
    
    eval_dataset = eval_dataset.map(
        prepare_text,
        num_proc=cpu_count(),
        remove_columns=column_names,
        desc="Preparing text for evaluation dataset"
    )
    
    return train_dataset, eval_dataset


def create_lora_config(config: Dict[str, Any]) -> LoraConfig:
    """Create LoRA configuration.
    
    Args:
        config: Configuration dictionary containing LoRA parameters
        
    Returns:
        LoraConfig object configured with LoRA parameters
    """
    lora_config = config.get('lora', {})
    
    return LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=lora_config.get('r', 64),  # LoRA rank
        lora_alpha=lora_config.get('lora_alpha', 32),  # LoRA alpha
        lora_dropout=lora_config.get('lora_dropout', 0.1),  # LoRA dropout
        bias=lora_config.get('bias', 'none'),  # Bias type: 'none', 'all', or 'lora_only'
        target_modules=lora_config.get('target_modules', None),  # Auto-detect if None
        modules_to_save=lora_config.get('modules_to_save', None),  # Additional modules to train
    )


def get_target_modules(model_name: str) -> list:
    """Get target modules for LoRA based on model architecture.
    
    Args:
        model_name: Name of the model
        
    Returns:
        List of target module names for LoRA
    """
    model_name_lower = model_name.lower()
    
    if 'llama' in model_name_lower or 'llama-3' in model_name_lower:
        # For LLaMA models, target q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj
        return ['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj']
    elif 'gemma' in model_name_lower:
        # For Gemma models
        return ['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj']
    elif 'phi' in model_name_lower:
        # For Phi models
        return ['q_proj', 'k_proj', 'v_proj', 'dense']
    elif 'qwen' in model_name_lower:
        # For Qwen models
        return ['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj']
    else:
        # Default: try common attention and MLP modules
        return ['q_proj', 'k_proj', 'v_proj', 'o_proj']


def create_sft_config(config: Dict[str, Any], output_path: str) -> SFTConfig:
    """Create SFT training configuration with auto-adjustment for GPU memory.
    
    Args:
        config: Configuration dictionary containing training parameters
        output_path: Path where training outputs will be saved
        
    Returns:
        SFTConfig object configured with training parameters
    """
    # Get max_seq_length for tokenization (will be handled in tokenizer)
    max_seq_length = config.get('max_seq_length', 1024)
    train_batch_size = config.get('train_batch_size', 2)
    eval_batch_size = config.get('eval_batch_size', 2)
    gradient_accumulation_steps = config.get('gradient_accumulation_steps', 64)
    
    # Auto-adjust batch size and max_seq_length based on GPU memory
    if torch.cuda.is_available():
        gpu_memory_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        
        if gpu_memory_gb <= 12:
            # GPU 12GB: Conservative limits
            if max_seq_length > 1024:
                print(f"⚠ Warning: max_seq_length {max_seq_length} may be too large for GPU 12GB")
                print(f"  Consider reducing to 1024 or 512")
            
            if train_batch_size > 4:
                print(f"⚠ Warning: batch_size {train_batch_size} may be too large for GPU 12GB")
                print(f"  Consider reducing to 2-4")
            
            # Auto-limit based on sequence length
            if max_seq_length >= 2048:
                max_batch_size = 2
            elif max_seq_length >= 1024:
                max_batch_size = 4
            else:
                max_batch_size = 8
            
            if train_batch_size > max_batch_size:
                print(f"⚠ Auto-adjusting: batch_size {train_batch_size} -> {max_batch_size} for seq_len {max_seq_length}")
                train_batch_size = max_batch_size
                eval_batch_size = max_batch_size
                # Increase gradient accumulation to maintain effective batch size
                effective_batch = train_batch_size * gradient_accumulation_steps
                if effective_batch < 64:
                    gradient_accumulation_steps = max(64, gradient_accumulation_steps * 2)
                    print(f"  Increasing gradient_accumulation_steps to {gradient_accumulation_steps}")
    
    # Build SFTConfig without max_seq_length (it's not a valid parameter in some TRL versions)
    sft_config_dict = {
        'fp16': not torch.cuda.is_bf16_supported(),
        'bf16': torch.cuda.is_bf16_supported(),
        'do_eval': True,
        'num_train_epochs': config['num_train_epochs'],
        'per_device_eval_batch_size': eval_batch_size,
        'per_device_train_batch_size': train_batch_size,
        'gradient_accumulation_steps': gradient_accumulation_steps,
        'gradient_checkpointing': config['gradient_checkpointing'],
        'learning_rate': config['learning_rate'],
        'warmup_steps': config['warmup_steps'],
        'logging_strategy': config['logging_strategy'],
        'logging_steps': config['logging_steps'],
        'log_level': config['log_level'],
        'lr_scheduler_type': config['lr_scheduler_type'],
        'save_strategy': config['save_strategy'],
        'eval_strategy': config['eval_strategy'],
        'report_to': 'wandb',
        'output_dir': output_path,
        'overwrite_output_dir': True,
        'weight_decay': config.get('weight_decay', 0.001),
        'save_total_limit': None,
        'seed': RANDOM_SEED,
        'push_to_hub': False,
        'dataset_text_field': config.get('dataset_text_field', 'text'),
        'dataloader_pin_memory': False,  # Reduce memory overhead
        'dataloader_num_workers': 0,  # Reduce memory overhead
        'dataloader_drop_last': True,  # Drop incomplete batches
    }
    
    # Try to add max_seq_length if supported (some TRL versions support it)
    try:
        sft_config = SFTConfig(**sft_config_dict, max_seq_length=max_seq_length)
    except TypeError:
        # If max_seq_length is not supported, create without it
        # We'll handle max_length in tokenizer instead
        sft_config = SFTConfig(**sft_config_dict)
        # Store max_seq_length for later use in tokenization
        sft_config.max_seq_length = max_seq_length
    
    print(f"Final training configuration:")
    print(f"  Batch size: {train_batch_size}")
    print(f"  Gradient accumulation: {gradient_accumulation_steps}")
    print(f"  Effective batch size: {train_batch_size * gradient_accumulation_steps}")
    print(f"  Max sequence length: {max_seq_length}")
    
    return sft_config


def print_trainable_parameters(model):
    """Print trainable parameters in the model.
    
    Args:
        model: Model instance
    """
    trainable_params = 0
    all_param = 0
    for _, param in model.named_parameters():
        all_param += param.numel()
        if param.requires_grad:
            trainable_params += param.numel()
    
    print(f"\n{'='*80}")
    print(f"Trainable params: {trainable_params:,} || All params: {all_param:,} || Trainable%: {100 * trainable_params / all_param:.4f}%")
    print(f"{'='*80}\n")


def parse_arguments():
    """Parse command line arguments for LoRA training."""
    parser = argparse.ArgumentParser(
        description="Train LLM with LoRA (Low-Rank Adaptation)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    parser.add_argument(
        '--config',
        type=str,
        default='config.yml',
        help='Path to configuration YAML file'
    )
    
    parser.add_argument(
        '--model-name',
        type=str,
        default=None,
        help='Model name to use. Overrides config file.'
    )
    
    parser.add_argument(
        '--tele-data-path',
        type=str,
        default=None,
        help='Path to Tele-Data directory. Overrides config file.'
    )
    
    parser.add_argument(
        '--tele-data-subset',
        type=str,
        choices=['full', 'arxiv', 'standard', 'web', 'wiki'],
        default=None,
        help='Tele-Data subset to use. Overrides config file.'
    )
    
    parser.add_argument(
        '--dry-run',
        action='store_true',
        help='Perform a dry run: load config, dataset, and model but do not train'
    )
    
    return parser.parse_args()


def main():
    """Main LoRA training pipeline."""
    args = parse_arguments()
    
    # Load configuration
    config = load_config(args.config)
    
    # Override config with command line arguments
    if args.model_name is not None:
        config['model_name'] = args.model_name
        print(f"Model name overridden from command line: {args.model_name}")
    
    if args.tele_data_path is not None:
        config['tele_data_path'] = args.tele_data_path
        print(f"Tele-Data path overridden from command line: {args.tele_data_path}")
    
    if args.tele_data_subset is not None:
        config['tele_data_subset'] = args.tele_data_subset
        print(f"Tele-Data subset overridden from command line: {args.tele_data_subset}")
    
    print("Training mode: LoRA Fine-Tuning")
    
    # Dry run check
    if args.dry_run:
        print("\n" + "="*80)
        print("DRY RUN MODE - No training will be performed")
        print("="*80 + "\n")
    
    # Setup authentication
    setup_authentication(config)
    
    # Load model and tokenizer
    print("Loading model and tokenizer...")
    model, tokenizer = load_model_and_tokenizer(config)
    
    # Get target modules for LoRA
    model_name = config['model_name']
    target_modules = config.get('lora', {}).get('target_modules')
    if target_modules is None:
        target_modules = get_target_modules(model_name)
        print(f"Auto-detected target modules: {target_modules}")
    
    # Create LoRA configuration
    print("Creating LoRA configuration...")
    lora_config_dict = config.get('lora', {})
    lora_config_dict['target_modules'] = target_modules
    
    # Update config with target_modules
    if 'lora' not in config:
        config['lora'] = {}
    config['lora'].update(lora_config_dict)
    
    lora_config = create_lora_config(config)
    print(f"LoRA Configuration:")
    print(f"  Rank (r): {lora_config.r}")
    print(f"  Alpha: {lora_config.lora_alpha}")
    print(f"  Dropout: {lora_config.lora_dropout}")
    print(f"  Target modules: {lora_config.target_modules}")
    print(f"  Bias: {lora_config.bias}")
    
    # Apply LoRA to model
    print("Applying LoRA to model...")
    model = get_peft_model(model, lora_config)
    
    # Print trainable parameters
    print_trainable_parameters(model)
    
    # Prepare datasets
    print("Preparing datasets...")
    train_dataset, eval_dataset = prepare_datasets(config, tokenizer)
    
    # Print sample data for inspection
    print_dataset_samples(train_dataset)
    
    # Generate paths
    model_name_short = config['model_name'].split("/")[-1]
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M")
    output_path, save_path = generate_paths(config, model_name_short, timestamp, training_mode='lora')
    
    print(f"\nOutput path: {output_path}")
    print(f"Save path: {save_path}\n")
    
    # Print GPU info
    print_gpu_info()
    
    # If dry run, exit here
    if args.dry_run:
        print("\n" + "="*80)
        print("DRY RUN COMPLETE - All checks passed. Ready to train.")
        print("="*80 + "\n")
        return
    
    # Create SFT configuration
    print("Creating SFT configuration...")
    sft_config = create_sft_config(config, output_path)
    
    # Get max_seq_length for tokenization
    max_seq_length = config.get('max_seq_length', 2048)
    if hasattr(sft_config, 'max_seq_length'):
        max_seq_length = sft_config.max_seq_length
    
    # Initialize trainer
    print("Initializing trainer...")
    # SFTTrainer uses 'processing_class' for tokenizer, not 'tokenizer'
    trainer_kwargs = {
        'model': model,
        'args': sft_config,
        'train_dataset': train_dataset,
        'eval_dataset': eval_dataset,
        'processing_class': tokenizer,
    }
    
    # Try to add max_seq_length if SFTTrainer supports it
    try:
        trainer = SFTTrainer(**trainer_kwargs, max_seq_length=max_seq_length)
    except TypeError:
        # If max_seq_length is not supported, create without it
        # SFTTrainer will use tokenizer's default max_length
        trainer = SFTTrainer(**trainer_kwargs)
    
    # Train model
    print("Starting training...")
    trainer.train()
    
    # Save model and tokenizer
    print(f"Saving model to {save_path}...")
    trainer.save_model()
    
    # Save LoRA adapters separately
    lora_save_path = os.path.join(save_path, "lora_adapters")
    model.save_pretrained(lora_save_path)
    tokenizer.save_pretrained(save_path)
    
    print(f"LoRA adapters saved to: {lora_save_path}")
    print(f"Full model (base + adapters) saved to: {save_path}")
    print("Training completed successfully!")
    wandb.finish()


if __name__ == "__main__":
    main()

# python sft/lora_train.py --config sft/config.yml --model-name meta-llama/Llama-3.2-1B --tele-data-subset wiki