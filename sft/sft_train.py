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
from transformers import AutoTokenizer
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


def filter_valid_messages(example: Dict) -> bool:
    """Filter examples that have valid message content.
    
    Args:
        example: Dataset example containing message field
        
    Returns:
        True if all messages have non-None content, False otherwise
    """
    return all(m.get("content") is not None for m in example["message"])


def apply_chat_template(example: Dict, tokenizer: AutoTokenizer, system_prompt: str) -> Dict:
    """Apply chat template to convert messages to text format.
    
    Args:
        example: Dataset example containing message field
        tokenizer: Tokenizer instance to apply chat template
        system_prompt: System prompt string
        
    Returns:
        Example with added 'text' field containing formatted chat
    """
    messages = example["message"]
    example["text"] = tokenizer.apply_chat_template(messages, tokenize=False)
    return example


def prepare_datasets(config: Dict[str, Any], tokenizer: AutoTokenizer) -> Tuple[Dataset, Dataset]:
    """Load and prepare training and evaluation datasets for SFT.
    
    Args:
        config: Configuration dictionary containing dataset paths
        tokenizer: Tokenizer instance for chat template application
        
    Returns:
        Tuple of (train_dataset, eval_dataset)
    """
    cache_dir = config.get('cache_dir')
    system_prompt = config.get('system_prompt', '')
    
    # Load training dataset
    train_dataset = load_dataset(config['data_path_train'], cache_dir=cache_dir)
    train_dataset = train_dataset.filter(
        filter_valid_messages,
        desc="Filtering training dataset"
    )
    
    # Load evaluation dataset
    eval_dataset = load_dataset(config['data_path_eval'], cache_dir=cache_dir)
    eval_dataset = eval_dataset.filter(
        filter_valid_messages,
        desc="Filtering evaluation dataset"
    )
    
    # Apply chat template to both datasets
    column_names = list(train_dataset["train"].features)
    
    train_dataset = train_dataset.map(
        apply_chat_template,
        num_proc=cpu_count(),
        fn_kwargs={"tokenizer": tokenizer, "system_prompt": system_prompt},
        remove_columns=column_names,
        desc="Applying chat template to training dataset"
    )
    
    eval_dataset = eval_dataset.map(
        apply_chat_template,
        num_proc=cpu_count(),
        fn_kwargs={"tokenizer": tokenizer, "system_prompt": system_prompt},
        remove_columns=column_names,
        desc="Applying chat template to evaluation dataset"
    )
    
    return train_dataset['train'], eval_dataset


def create_sft_config(config: Dict[str, Any], output_path: str) -> SFTConfig:
    """Create SFT training configuration.
    
    Args:
        config: Configuration dictionary containing training parameters
        output_path: Path where training outputs will be saved
        
    Returns:
        SFTConfig object configured with training parameters
    """
    return SFTConfig(
        fp16=not torch.cuda.is_bf16_supported(),
        bf16=torch.cuda.is_bf16_supported(),
        do_eval=True,
        num_train_epochs=config['num_train_epochs'],
        per_device_eval_batch_size=config['eval_batch_size'],
        per_device_train_batch_size=config['train_batch_size'],
        gradient_accumulation_steps=config['gradient_accumulation_steps'],
        gradient_checkpointing=config['gradient_checkpointing'],
        learning_rate=config['learning_rate'],
        warmup_steps=config['warmup_steps'],
        logging_strategy=config['logging_strategy'],
        logging_steps=config['logging_steps'],
        log_level=config['log_level'],
        lr_scheduler_type=config['lr_scheduler_type'],
        save_strategy=config['save_strategy'],
        eval_strategy=config['eval_strategy'],
        report_to='wandb',
        output_dir=output_path,
        overwrite_output_dir=True,
        weight_decay=config['weight_decay'],
        save_total_limit=None,
        seed=RANDOM_SEED,
        push_to_hub=False,
        dataset_text_field=config['dataset_text_field'],
        max_seq_length=config.get('max_seq_length', 2048),
        deepspeed=config.get('deepspeed'),
    )


def parse_arguments():
    """Parse command line arguments for SFT training."""
    parser = argparse.ArgumentParser(
        description="Train LLM with Supervised Fine-Tuning (SFT)",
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
        '--dry-run',
        action='store_true',
        help='Perform a dry run: load config, dataset, and model but do not train'
    )
    
    return parser.parse_args()


def main():
    """Main SFT training pipeline."""
    args = parse_arguments()
    
    # Load configuration
    config = load_config(args.config)
    
    # Override config with command line arguments
    if args.model_name is not None:
        config['model_name'] = args.model_name
        print(f"Model name overridden from command line: {args.model_name}")
    
    print("Training mode: SFT (Supervised Fine-Tuning)")
    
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
    output_path, save_path = generate_paths(config, model_name, timestamp, training_mode='sft')
    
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
    
    # Initialize trainer
    print("Initializing trainer...")
    trainer = SFTTrainer(
        model=model,
        args=sft_config,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        processing_class=tokenizer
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