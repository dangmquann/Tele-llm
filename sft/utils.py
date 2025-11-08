import os
import sys
import yaml
from typing import Dict, Any, Tuple
import torch
import wandb
import huggingface_hub
from transformers import AutoModelForCausalLM, AutoTokenizer
import logging

# Add parent directory to path
script_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(script_dir)
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

# Constants
RANDOM_SEED = 42
SAMPLE_SIZE = 3
PAD_TOKEN = "<|reserved_special_token_0|>"

def load_config(config_path: str) -> Dict[str, Any]:
    """Load configuration from YAML file.
    
    Args:
        config_path: Path to the YAML configuration file
        
    Returns:
        Dictionary containing configuration parameters
        
    Raises:
        FileNotFoundError: If config file doesn't exist
        yaml.YAMLError: If YAML parsing fails
    """
    # If config_path is relative and doesn't exist, try in script directory
    if not os.path.isabs(config_path) and not os.path.exists(config_path):
        script_dir = os.path.dirname(os.path.abspath(__file__))
        alt_path = os.path.join(script_dir, config_path)
        if os.path.exists(alt_path):
            config_path = alt_path
    
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Configuration file not found: {config_path}")
    
    with open(config_path, 'r') as stream:
        try:
            return yaml.safe_load(stream)
        except yaml.YAMLError as exc:
            raise yaml.YAMLError(f"Error parsing YAML file: {exc}")


def setup_authentication(config: Dict[str, Any]) -> None:
    """Setup authentication for HuggingFace Hub and Weights & Biases.
    
    Robust to offline environments: if login fails, switch to offline/no-op.
    """
    # HuggingFace auth (robust)
    hf_token = config.get('huggingface_access_key')
    try:
        if hf_token:
            huggingface_hub.login(hf_token)
            logging.info("HuggingFace Hub authenticated")
        else:
            logging.info("HuggingFace token not provided; proceeding without login")
    except Exception as e:
        logging.warning(f"HuggingFace login failed: {e}. Switching to offline cache-only mode.")
        os.environ['HF_HUB_OFFLINE'] = '1'

    # Weights & Biases setup (robust)
    use_wandb = config.get('use_wandb', True)
    wandb_mode = config.get('wandb_mode', 'online')

    if not use_wandb or wandb_mode == 'disabled':
        os.environ['WANDB_DISABLED'] = 'true'
        logging.info("Weights & Biases disabled by configuration")
        return

    try:
        wandb_key = config.get('wandb_access_key')
        if wandb_key:
            wandb.login(key=wandb_key, timeout=30)
        wandb.init(project=config.get('wandb_project', 'Tele-LLMs'), mode=wandb_mode)
        logging.info("Weights & Biases initialized")
    except Exception as e:
        logging.warning(f"Wandb init failed: {e}. Disabling wandb.")
        os.environ['WANDB_DISABLED'] = 'true'


def load_model_and_tokenizer(config: Dict[str, Any]) -> tuple:
    """Load model and tokenizer from HuggingFace Hub.
    
    Args:
        config: Configuration dictionary containing model and tokenizer information
        
    Returns:
        Tuple containing model and tokenizer instances
    """
    model_name = config['model_name']
    cache_dir = os.path.expanduser(config.get('cache_dir', '~/.cache/huggingface/hub'))
    local_only_env = os.environ.get('HF_HUB_OFFLINE', '0') == '1'
    local_files_only = bool(config.get('local_files_only', local_only_env))

    logging.info(f"Loading model from HuggingFace Hub: {model_name} (local_files_only={local_files_only})")
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
        device_map="auto",
        cache_dir=cache_dir,
        local_files_only=local_files_only,
    )
    logging.info("Model loaded successfully")
    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        cache_dir=cache_dir,
        local_files_only=local_files_only,
        use_fast=True,
    )
    logging.info("Tokenizer loaded successfully")

    # Configure model for training
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()

    # Configure tokenizer padding 
    tokenizer.add_special_tokens({'pad_token': PAD_TOKEN})
    model.config.pad_token_id = tokenizer.pad_token_id
    tokenizer.padding_side = "right"
    logging.info(f"Model and tokenizer configured successfully")

    return model, tokenizer


def print_gpu_info() -> None:
    """ Print GPU information and memory usage."""
    if not torch.cuda.is_available():
        logging.info("No GPU available")
        return 
    
    gpu_stats = torch.cuda.get_device_properties(0)
    start_gpu_memory = round(torch.cuda.max_memory_reserved() / 1024**3, 3)
    max_memory = round(gpu_stats.total_memory / 1024**3, 3)

    logging.info(f"GPU information:")
    logging.info(f"Name: {gpu_stats.name}")
    logging.info(f"Total memory: {max_memory} GB")
    logging.info(f"Reserved memory: {start_gpu_memory} GB")


def print_dataset_samples(dataset, num_samples: int = SAMPLE_SIZE) -> None:
    """ Print random sample from the dataset."""
    import random
    indices = random.sample(range(len(dataset)), num_samples)

    for idx in indices:
        sample = dataset[idx]
        logging.info(f"Sample {idx}: {sample}")
        logging.info(f"Sample length: {len(sample['text'])}")
        logging.info(f"Sample content: {sample['text']}")


def generate_paths(config: Dict[str, Any], model_name: str, timestamp: str, training_mode: str = 'sft') -> Tuple[str, str]:
    """Generate output and save paths for training.
    
    Args:
        config: Configuration dictionary containing base paths
        model_name: Name of the model (last part of model path)
        timestamp: Timestamp string for unique directory naming
        training_mode: 'pretrain', 'sft', or 'lora' (default: 'sft')
        
    Returns:
        Tuple of (output_path, save_path)
    """
    if training_mode == 'pretrain':
        output_suffix = 'pretrain'
        save_suffix = 'pretrain'
    elif training_mode == 'lora':
        output_suffix = 'lora'
        save_suffix = 'lora'
    else:
        output_suffix = 'edu'
        save_suffix = 'sft'
    
    output_path = os.path.join(
        config['output_path'],
        f'{model_name}_output_{output_suffix}_{timestamp}'
    )
    save_path = os.path.join(
        config['save_path'],
        f'{model_name}_save_model_{save_suffix}_{timestamp}'
    )
    
    return output_path, save_path