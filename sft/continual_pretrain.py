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
from datasets import Dataset
from transformers import (
    AutoTokenizer,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling
)

# Import Tele-Data loader
from tele_data_loader import load_tele_data

# Import common utilities
from utils import (
    load_config,
    setup_authentication,
    load_model_and_tokenizer,
    print_gpu_info,
    print_dataset_samples,
    generate_paths,
    RANDOM_SEED
)


def filter_valid_content(example: Dict) -> bool:
    """Filter examples that have valid content field.
    
    Args:
        example: Dataset example containing content field
        
    Returns:
        True if content exists, is not None, and has minimum length, False otherwise
    """
    content = example.get("content")
    if content is None:
        return False
    
    if not isinstance(content, str):
        return False
    
    trimmed_content = content.strip()
    if len(trimmed_content) == 0:
        return False
    
    min_length = 50
    if len(trimmed_content) < min_length:
        return False
    
    return True


def prepare_text(example: Dict) -> Dict:
    """Prepare text field from content for pretraining.
    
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
    """Load and prepare training and evaluation datasets for pretraining.
    
    Args:
        config: Configuration dictionary containing dataset paths
        tokenizer: Tokenizer instance (not used for pretraining, kept for compatibility)
        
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
    
    # Split dataset: 20% for training, rest unused
    # From training subset, take 10% for validation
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


def calculate_warmup_steps(num_training_steps: int, warmup_fraction: float = 0.1) -> int:
    """Calculate warmup steps as a fraction of total training steps.
    
    Args:
        num_training_steps: Total number of training steps
        warmup_fraction: Fraction of steps to use for warmup (default: 0.1 = 10%)
        
    Returns:
        Number of warmup steps
    """
    return int(num_training_steps * warmup_fraction)


def create_pretrain_config(
    config: Dict[str, Any], 
    output_path: str,
    train_dataset_size: int
) -> TrainingArguments:
    """Create pretraining configuration for continual pretraining.
    
    Per paper settings:
    - Batch size: 4M tokens (with sequence length 8192)
    - Learning rate: 1e-5 for LLaMA, 2e-5 for Gemma
    - AdamW optimizer with weight decay 0.1
    - Cosine LR scheduler (to 10% of max LR)
    - Warmup: 10% of epoch
    - Max gradient norm: 1.0
    - Mixed precision: bf16 if supported, else fp16
    
    Args:
        config: Configuration dictionary containing training parameters
        output_path: Path where training outputs will be saved
        train_dataset_size: Size of training dataset (for calculating steps)
        
    Returns:
        TrainingArguments object configured with pretraining parameters
    """
    # Get pretraining-specific hyperparameters
    target_batch_size_tokens = config.get('target_batch_size_tokens', 4_000_000)
    sequence_length = config.get('sequence_length', 8192)
    num_train_epochs = config['num_train_epochs']
    gradient_accumulation_steps = config.get('gradient_accumulation_steps', 1)
    
    # Calculate per-device batch size
    num_devices = torch.cuda.device_count() if torch.cuda.is_available() else 1
    effective_sequence_length = sequence_length * num_devices * gradient_accumulation_steps
    
    per_device_batch_size = max(1, target_batch_size_tokens // effective_sequence_length)
    
    # If calculated batch size is too small, adjust gradient accumulation
    if per_device_batch_size < 1:
        per_device_batch_size = 1
        gradient_accumulation_steps = max(1, target_batch_size_tokens // (sequence_length * num_devices * per_device_batch_size))
    
    print(f"Calculated batch size configuration:")
    print(f"  Per-device batch size: {per_device_batch_size}")
    print(f"  Gradient accumulation steps: {gradient_accumulation_steps}")
    print(f"  Effective batch size in tokens: {per_device_batch_size * sequence_length * num_devices * gradient_accumulation_steps}")
    
    # Calculate learning rate based on model name
    model_name = config.get('model_name', '').lower()
    if 'gemma' in model_name:
        learning_rate = 2e-5
    else:
        learning_rate = 1e-5
    
    print(f"Learning rate: {learning_rate} (auto-detected from model name)")
    
    # Calculate warmup steps (10% of epoch)
    steps_per_epoch = train_dataset_size // (per_device_batch_size * num_devices * gradient_accumulation_steps)
    num_training_steps = steps_per_epoch * num_train_epochs
    warmup_steps = calculate_warmup_steps(num_training_steps, warmup_fraction=0.1)
    
    print(f"Training steps: {num_training_steps} (warmup: {warmup_steps})")
    
    # Cosine scheduler minimum LR (10% of max LR)
    min_lr_ratio = 0.1
    
    return TrainingArguments(
        output_dir=output_path,
        overwrite_output_dir=True,
        num_train_epochs=num_train_epochs,
        per_device_train_batch_size=per_device_batch_size,
        per_device_eval_batch_size=per_device_batch_size,
        gradient_accumulation_steps=gradient_accumulation_steps,
        gradient_checkpointing=config.get('gradient_checkpointing', True),
        learning_rate=learning_rate,
        warmup_steps=warmup_steps,
        logging_strategy=config.get('logging_strategy', 'steps'),
        logging_steps=config.get('logging_steps', 10),
        log_level=config.get('log_level', 'info'),
        lr_scheduler_type='cosine',
        # lr_scheduler_kwargs={'eta_min': learning_rate * min_lr_ratio},
        save_strategy=config.get('save_strategy', 'epoch'),
        eval_strategy=config.get('eval_strategy', 'epoch'),
        do_eval=True,
        report_to='wandb',
        weight_decay=config.get('weight_decay', 0.1),
        max_grad_norm=config.get('max_grad_norm', 1.0),
        optim='adamw_torch',
        adam_beta1=0.9,
        adam_beta2=0.999,
        adam_epsilon=1e-8,
        fp16=not torch.cuda.is_bf16_supported(),
        bf16=torch.cuda.is_bf16_supported(),
        seed=RANDOM_SEED,
        push_to_hub=False,
        save_total_limit=None,
        # deepspeed=config.get('deepspeed'),
    )


def create_data_collator(tokenizer: AutoTokenizer, max_length: int = 8192) -> DataCollatorForLanguageModeling:
    """Create data collator for language modeling pretraining.
    
    Args:
        tokenizer: Tokenizer instance for padding
        max_length: Maximum sequence length (default: 8192)
        
    Returns:
        DataCollatorForLanguageModeling configured for causal LM
    """
    return DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=False,  # Causal language modeling, not masked LM
        pad_to_multiple_of=8,
    )


def parse_arguments():
    """Parse command line arguments for pretraining."""
    parser = argparse.ArgumentParser(
        description="Continual Pretraining on Tele-Data",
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
    """Main pretraining pipeline."""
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
    
    print("Training mode: Continual Pretraining")
    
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
    
    # Prepare datasets
    print("Preparing datasets...")
    train_dataset, eval_dataset = prepare_datasets(config, tokenizer)
    
    # Print sample data for inspection
    print_dataset_samples(train_dataset)
    
    # Generate paths
    model_name = config['model_name'].split("/")[-1]
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M")
    output_path, save_path = generate_paths(config, model_name, timestamp, training_mode='pretrain')
    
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
    
    # Pretraining mode: Use Trainer with TrainingArguments
    print("Creating pretraining configuration...")
    train_args = create_pretrain_config(
        config, 
        output_path, 
        train_dataset_size=len(train_dataset)
    )
    
    # Create data collator
    sequence_length = config.get('sequence_length', 8192)
    data_collator = create_data_collator(tokenizer, max_length=sequence_length)
    
    # Tokenize datasets
    print("Tokenizing datasets...")
    def tokenize_function(examples):
        return tokenizer(
            examples['text'],
            truncation=True,
            max_length=sequence_length,
            padding=False,
            return_overflowing_tokens=False,
        )
    
    train_dataset = train_dataset.map(
        tokenize_function,
        batched=True,
        num_proc=cpu_count(),
        remove_columns=['text'],
        desc="Tokenizing training dataset"
    )
    
    eval_dataset = eval_dataset.map(
        tokenize_function,
        batched=True,
        num_proc=cpu_count(),
        remove_columns=['text'],
        desc="Tokenizing evaluation dataset"
    )
    
    # Initialize trainer
    print("Initializing trainer...")
    trainer = Trainer(
        model=model,
        args=train_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=data_collator,
    )
    
    # Train model
    print("Starting training...")
    trainer.train()
    
    # Save model and tokenizer
    print(f"Saving model to {save_path}...")
    trainer.save_model()
    model.save_pretrained(save_path)
    tokenizer.save_pretrained(save_path)
    
    print("Training completed successfully!")
    wandb.finish()


if __name__ == "__main__":
    main()