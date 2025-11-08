#!/usr/bin/env python3
"""
Evaluation script for Tele-Eval dataset using LLM-Eval metric.

This script evaluates base model and LoRA fine-tuned model on Tele-Eval dataset
using Mixtral 8x7B-Instruct as a judge to determine correctness.

Concept of script : 
- Load models 
- Load Tele-Eval dataset
- Generate answers
- LLM evaluate judge
- Output 
- Commandline arguments
"""

import os
import sys
import json
import argparse
from datetime import datetime
from typing import Dict, List, Tuple, Optional
from pathlib import Path

import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
from load_llm_judge import llm_judge_local, llm_judge_openai, llm_judge_gemini

# Add parent directory to path for utils
script_dir = os.path.dirname(os.path.abspath(__file__))
if script_dir not in sys.path:
    sys.path.insert(0, script_dir)

from sft.utils import load_config, setup_authentication


def load_env_file(env_path: str = ".env") -> None:
    """Load environment variables from .env file.
    
    Args:
        env_path: Path to .env file (default: .env in current directory)
    """
    # Try to load from script directory first
    script_env = os.path.join(script_dir, env_path)
    if os.path.exists(script_env):
        env_path = script_env
    elif not os.path.exists(env_path):
        # Try current working directory
        cwd_env = os.path.join(os.getcwd(), env_path)
        if os.path.exists(cwd_env):
            env_path = cwd_env
        else:
            # .env file not found, skip loading
            return
    
    try:
        with open(env_path, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                # Skip empty lines and comments
                if not line or line.startswith('#'):
                    continue
                
                # Parse KEY=VALUE format
                if '=' in line:
                    key, value = line.split('=', 1)
                    key = key.strip()
                    value = value.strip()
                    
                    # Remove quotes if present
                    if value.startswith('"') and value.endswith('"'):
                        value = value[1:-1]
                    elif value.startswith("'") and value.endswith("'"):
                        value = value[1:-1]
                    
                    # Set environment variable if not already set
                    if key and value and key not in os.environ:
                        os.environ[key] = value
    except Exception as e:
        print(f"Warning: Could not load .env file from {env_path}: {e}")


# Load .env file at module import
load_env_file()


def load_base_model(model_name: str, config: Optional[Dict] = None) -> Tuple:
    """Load base model and tokenizer.
    
    Args:
        model_name: HuggingFace model name or path
        config: Optional config dict for authentication
        
    Returns:
        Tuple of (model, tokenizer)
    """
    print(f"Loading base model: {model_name}")
    
    if config:
        setup_authentication(config)
    
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
        device_map="auto",
    )
    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
    
    # Set padding token if not present
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        model.config.pad_token_id = tokenizer.eos_token_id
    
    print(f"✓ Base model loaded successfully")
    return model, tokenizer
    

def load_lora_model(base_model_name: str, lora_path: str, config: Optional[Dict] = None) -> Tuple:
    """Load base model with LoRA adapters.
    
    Args:
        base_model_name: HuggingFace base model name (can be overridden by adapter config)
        lora_path: Path to LoRA adapters directory
        config: Optional config dict for authentication
        
    Returns:
        Tuple of (model, tokenizer)
    """

    print(f"Loading LoRA model from: {lora_path}")
    
    if config:
        setup_authentication(config)
    
    # Determine adapter path
    if os.path.exists(os.path.join(lora_path, "lora_adapters")):
        adapter_path = os.path.join(lora_path, "lora_adapters")
    else:
        adapter_path = lora_path
    
    # Check if adapter config exists to get base model name
    adapter_config_path = os.path.join(adapter_path, "adapter_config.json")
    if os.path.exists(adapter_config_path):
        with open(adapter_config_path, 'r') as f:
            adapter_config = json.load(f)
            if 'base_model_name_or_path' in adapter_config:
                base_model_name = adapter_config['base_model_name_or_path']
                print(f"  Using base model from adapter config: {base_model_name}")
    
    # Load base model first
    base_model = AutoModelForCausalLM.from_pretrained(
        base_model_name,
        torch_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
        device_map="auto",
    )
    
    # Load LoRA adapters
    model = PeftModel.from_pretrained(base_model, adapter_path)
    model = model.merge_and_unload()  # Merge adapters for inference
    
    # Load tokenizer (prefer from lora_path, fallback to base model)
    if os.path.exists(os.path.join(lora_path, "tokenizer.json")):
        tokenizer = AutoTokenizer.from_pretrained(lora_path, use_fast=True)
    else:
        tokenizer = AutoTokenizer.from_pretrained(base_model_name, use_fast=True)
    
    # Set padding token if not present
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        model.config.pad_token_id = tokenizer.eos_token_id
    
    print(f"✓ LoRA model loaded successfully")
    return model, tokenizer
    

def load_judge_model(judge_model_name: str, config: Optional[Dict] = None) -> Tuple:
    """Load judge model (Mixtral 8x7B-Instruct).
    
    Args:
        judge_model_name: HuggingFace judge model name
        config: Optional config dict for authentication
        
    Returns:
        Tuple of (model, tokenizer)
    """
    print(f"Loading judge model: {judge_model_name}")
    
    if config:
        setup_authentication(config)
    
    model = AutoModelForCausalLM.from_pretrained(
        judge_model_name,
        torch_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
        device_map="auto",
    )
    tokenizer = AutoTokenizer.from_pretrained(judge_model_name, use_fast=True)
    
    # Set padding token if not present
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        model.config.pad_token_id = tokenizer.eos_token_id
    
    print(f"✓ Judge model loaded successfully")
    return model, tokenizer


def load_tele_eval(eval_data_path: str, num_samples: Optional[int] = None) -> List[Dict]:
    """Load Tele-Eval dataset from JSONL file.
    
    Args:
        eval_data_path: Path to Tele-Eval.jsonl file
        num_samples: Number of samples to load (None for all)
        
    Returns:
        List of dictionaries with 'Statement', 'Answer', 'id' keys
    """
    print(f"Loading Tele-Eval dataset from: {eval_data_path}")
    
    dataset = []
    with open(eval_data_path, 'r', encoding='utf-8') as f:
        for i, line in enumerate(f):
            if num_samples and i >= num_samples:
                break
            try:
                data = json.loads(line.strip())
                dataset.append({
                    'Statement': data['Statement'],
                    'Answer': data['Answer'],
                    'id': data['id']
                })
            except json.JSONDecodeError:
                print(f"  Warning: Invalid JSON on line {i+1}")
                continue
    
    print(f"✓ Tele-Eval dataset loaded successfully with {len(dataset)} samples")
    return dataset


def generate_answers(
    model, 
    tokenizer,
    question: str,
    max_new_tokens: int = 400,
    temperature: float = 0.7
) -> str:
    """Generate answer from model for a given question.
    
    Args:
        model: Model instance
        tokenizer: Tokenizer instance
        question: Question string
        max_new_tokens: Maximum number of tokens to generate
        temperature: Sampling temperature

    Returns:
        Generated answer string
    """
    prompt = f"{question}\n"
    
    try:
        inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512)
        device = next(model.parameters()).device
        inputs = {k: v.to(device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                do_sample=temperature > 0,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
        
        # Decode only the generated part
        generated_tokens = outputs[0][len(inputs['input_ids'][0]):]
        answer = tokenizer.decode(generated_tokens, skip_special_tokens=True)
        
        return answer.strip()
    except Exception as e:
        print(f"Error in generate_answers: {e}")
        return ""

def calculate_llm_eval_score(judge_results: List[str]) -> float:
    """Calculate LLM-Eval score.
    
    Formula: LLM-Eval = 100 × (1/N) × Σ 1{judge says Yes}
    
    Args:
        judge_results: List of "Yes" or "No" strings from judge
        
    Returns:
        LLM-Eval score as percentage
    """
    if not judge_results:
        return 0.0
    
    n = len(judge_results)
    correct_count = sum(1 for result in judge_results if result == "Yes")
    score = 100.0 * (correct_count / n)
    
    return score


def judge_answer(
    judge_type: str,
    question: str,
    model_answer: str,
    ground_truth: str,
    judge_model=None,
    judge_tokenizer=None,
    judge_model_name: Optional[str] = None
) -> str:
    """Wrapper function to call appropriate judge based on judge_type.
    
    Args:
        judge_type: 'local', 'openai', or 'gemini'
        question: Question string
        model_answer: Model's generated answer
        ground_truth: Ground truth answer
        judge_model: Local judge model (required if judge_type='local')
        judge_tokenizer: Local judge tokenizer (required if judge_type='local')
        judge_model_name: Model name for API (e.g., 'gpt-4o-mini' for OpenAI, 'gemini-pro' for Gemini)
        
    Returns:
        "Yes" or "No"
    """
    if judge_type == 'local':
        if judge_model is None or judge_tokenizer is None:
            raise ValueError("judge_model and judge_tokenizer are required for local judge")
        return llm_judge_local(judge_model, judge_tokenizer, question, model_answer, ground_truth)
    elif judge_type == 'openai':
        model_name = judge_model_name or "gpt-4o-mini"
        return llm_judge_openai(question, model_answer, ground_truth, model_name)
    elif judge_type == 'gemini':
        model_name = judge_model_name or "gemini-pro"
        return llm_judge_gemini(question, model_answer, ground_truth, model_name)
    else:
        raise ValueError(f"Unknown judge type: {judge_type}. Must be 'local', 'openai', or 'gemini'")


def evaluate_models(
    base_model,
    base_tokenizer,
    fine_tuned_model,
    fine_tuned_tokenizer,
    dataset: List[Dict],
    judge_type: str,
    judge_model=None,
    judge_tokenizer=None,
    judge_model_name: Optional[str] = None,
    max_new_tokens: int = 200,
    batch_size: int = 1
) -> Dict:
    """Evaluate both models on the dataset.
    
    Args:
        base_model: Base model instance
        base_tokenizer: Base model tokenizer
        fine_tuned_model: Fine-tuned model instance
        fine_tuned_tokenizer: Fine-tuned model tokenizer
        dataset: List of evaluation samples
        judge_type: Type of judge ('local', 'openai', 'gemini')
        judge_model: Judge model instance (required if judge_type='local')
        judge_tokenizer: Judge tokenizer instance (required if judge_type='local')
        judge_model_name: Model name for API judge (e.g., 'gpt-4o-mini', 'gemini-pro')
        max_new_tokens: Max tokens for generation
        batch_size: Batch size (currently not used, kept for future)
        
    Returns:
        Dictionary with evaluation results
    """
    results = []
    base_judge_results = []
    fine_tuned_judge_results = []
    
    print(f"\nEvaluating {len(dataset)} samples...")
    print(f"Using judge type: {judge_type}")
    
    for sample in tqdm(dataset, desc="Evaluating"):
        question = sample['Statement']
        ground_truth = sample['Answer']
        sample_id = sample['id']
        
        # Generate answers
        try:
            base_answer = generate_answers(
                base_model, base_tokenizer, question, max_new_tokens=max_new_tokens
            )
        except Exception as e:
            print(f"Error generating base answer for {sample_id}: {e}")
            base_answer = ""
        
        try:
            fine_tuned_answer = generate_answers(
                fine_tuned_model, fine_tuned_tokenizer, question, max_new_tokens=max_new_tokens
            )
        except Exception as e:
            print(f"Error generating fine-tuned answer for {sample_id}: {e}")
            fine_tuned_answer = ""
        
        # Judge evaluation
        try:
            base_judge = judge_answer(
                judge_type, question, base_answer, ground_truth,
                judge_model, judge_tokenizer, judge_model_name
            )
            base_judge_results.append(base_judge)
        except Exception as e:
            print(f"Error judging base answer for {sample_id}: {e}")
            base_judge = "No"
            base_judge_results.append(base_judge)
        
        try:
            fine_tuned_judge = judge_answer(
                judge_type, question, fine_tuned_answer, ground_truth,
                judge_model, judge_tokenizer, judge_model_name
            )
            fine_tuned_judge_results.append(fine_tuned_judge)
        except Exception as e:
            print(f"Error judging fine-tuned answer for {sample_id}: {e}")
            fine_tuned_judge = "No"
            fine_tuned_judge_results.append(fine_tuned_judge)
        
        results.append({
            'id': sample_id,
            'question': question,
            'ground_truth': ground_truth,
            'base_answer': base_answer,
            'fine_tuned_answer': fine_tuned_answer,
            'base_judge': base_judge,
            'fine_tuned_judge': fine_tuned_judge,
        })
    
    # Calculate scores
    base_score = calculate_llm_eval_score(base_judge_results)
    fine_tuned_score = calculate_llm_eval_score(fine_tuned_judge_results)
    improvement = fine_tuned_score - base_score
    
    return {
        'base_llm_eval_score': base_score,
        'fine_tuned_llm_eval_score': fine_tuned_score,
        'improvement': improvement,
        'results': results,
    }


def save_results(
    output_dir: str,
    base_model_name: str,
    fine_tuned_model_path: str,
    judge_type: str,
    judge_model_name: str,
    num_samples: int,
    evaluation_results: Dict
):
    """Save evaluation results to JSON and text files.
    
    Args:
        output_dir: Output directory path
        base_model_name: Base model name/path
        fine_tuned_model_path: Fine-tuned model path
        judge_type: Type of judge used ('local', 'openai', 'gemini')
        judge_model_name: Judge model name
        num_samples: Number of samples evaluated
        evaluation_results: Dictionary with evaluation results
    """
    os.makedirs(output_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # Prepare full results
    full_results = {
        'base_model': base_model_name,
        'fine_tuned_model': fine_tuned_model_path,
        'judge_type': judge_type,
        'judge_model': judge_model_name,
        'num_samples': num_samples,
        'base_llm_eval_score': evaluation_results['base_llm_eval_score'],
        'fine_tuned_llm_eval_score': evaluation_results['fine_tuned_llm_eval_score'],
        'improvement': evaluation_results['improvement'],
        'timestamp': timestamp,
        'results': evaluation_results['results'],
    }
    
    # Save JSON
    json_filename = os.path.join(output_dir, f"llm_eval_results_{timestamp}.json")
    with open(json_filename, 'w', encoding='utf-8') as f:
        json.dump(full_results, f, indent=2, ensure_ascii=False)
    
    # Save text report
    txt_filename = os.path.join(output_dir, f"llm_eval_report_{timestamp}.txt")
    with open(txt_filename, 'w', encoding='utf-8') as f:
        f.write("=" * 80 + "\n")
        f.write("LLM-EVAL EVALUATION REPORT\n")
        f.write("=" * 80 + "\n\n")
        
        f.write(f"Base Model: {base_model_name}\n")
        f.write(f"Fine-tuned Model: {fine_tuned_model_path}\n")
        f.write(f"Judge Type: {judge_type}\n")
        f.write(f"Judge Model: {judge_model_name}\n")
        f.write(f"Number of Samples: {num_samples}\n")
        f.write(f"Timestamp: {timestamp}\n\n")
        
        f.write("-" * 80 + "\n")
        f.write("SCORES\n")
        f.write("-" * 80 + "\n")
        f.write(f"Base Model LLM-Eval Score: {evaluation_results['base_llm_eval_score']:.2f}%\n")
        f.write(f"Fine-tuned Model LLM-Eval Score: {evaluation_results['fine_tuned_llm_eval_score']:.2f}%\n")
        f.write(f"Improvement: {evaluation_results['improvement']:.2f}%\n\n")
        
        f.write("=" * 80 + "\n")
        f.write("DETAILED RESULTS\n")
        f.write("=" * 80 + "\n\n")
        
        for i, result in enumerate(evaluation_results['results'][:10], 1):  # Show first 10
            f.write(f"\nSample {i} (ID: {result['id']})\n")
            f.write("-" * 80 + "\n")
            f.write(f"Question: {result['question']}\n\n")
            f.write(f"Ground Truth: {result['ground_truth']}\n\n")
            f.write(f"Base Answer: {result['base_answer']}\n")
            f.write(f"Base Judge: {result['base_judge']}\n\n")
            f.write(f"Fine-tuned Answer: {result['fine_tuned_answer']}\n")
            f.write(f"Fine-tuned Judge: {result['fine_tuned_judge']}\n\n")
    
    print(f"\n{'='*80}")
    print(f"Results saved to:")
    print(f"  JSON: {json_filename}")
    print(f"  Report: {txt_filename}")
    print(f"{'='*80}\n")


def parse_arguments():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Evaluate models on Tele-Eval using LLM-Eval metric",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    parser.add_argument(
        '--base-model',
        type=str,
        default='meta-llama/Llama-3.2-1B',
        help='Base model name or path'
    )
    
    parser.add_argument(
        '--fine-tuned-model',
        type=str,
        default='save_model/Llama-3.2-1B_save_model_lora_2025-11-06_17-33/',
        help='Path to LoRA adapters directory'
    )
    
    parser.add_argument(
        '--judge-type',
        type=str,
        choices=['local', 'openai', 'gemini'],
        default='openai',
        help='Judge type: local (Mixtral), openai (GPT), or gemini'
    )
    
    parser.add_argument(
        '--judge-model',
        type=str,
        default=None,
        help='Judge model name. For local: mistralai/Mixtral-8x7B-Instruct-v0.1. For openai: gpt-4o-mini (default). For gemini: gemini-pro (default)'
    )
    
    parser.add_argument(
        '--eval-data',
        type=str,
        default='Tele-Eval/Tele-Eval.jsonl',
        help='Path to Tele-Eval.jsonl file'
    )
    
    parser.add_argument(
        '--num-samples',
        type=int,
        default=None,
        help='Number of samples to evaluate (None for all)'
    )
    
    parser.add_argument(
        '--output-dir',
        type=str,
        default='results/',
        help='Output directory for results'
    )
    
    parser.add_argument(
        '--config',
        type=str,
        default=None,
        help='Config file path (for HuggingFace token)'
    )
    
    parser.add_argument(
        '--max-new-tokens',
        type=int,
        default=400,
        help='Maximum number of tokens to generate'
    )
    
    parser.add_argument(
        '--batch-size',
        type=int,
        default=1,
        help='Batch size for generation (currently not used)'
    )
    
    return parser.parse_args()


def main():
    """Main evaluation pipeline."""
    args = parse_arguments()
    
    print("=" * 80)
    print("LLM-EVAL EVALUATION")
    print("=" * 80)
    print(f"Base Model: {args.base_model}")
    print(f"Fine-tuned Model: {args.fine_tuned_model}")
    print(f"Judge Type: {args.judge_type}")
    print(f"Judge Model: {args.judge_model or 'default'}")
    print(f"Eval Data: {args.eval_data}")
    print(f"Num Samples: {args.num_samples or 'All'}")
    print("=" * 80 + "\n")
    
    # Load config if provided
    config = None
    if args.config:
        config = load_config(args.config)
    
    # Load models
    print("Loading models...")
    base_model, base_tokenizer = load_base_model(args.base_model, config)
    
    fine_tuned_model, fine_tuned_tokenizer = load_lora_model(
        args.base_model, args.fine_tuned_model, config
    )
    
    # Load judge model only if using local judge
    judge_model = None
    judge_tokenizer = None
    judge_model_name = args.judge_model
    
    if args.judge_type == 'local':
        judge_model_name = judge_model_name or 'mistralai/Mixtral-8x7B-Instruct-v0.1'
        judge_model, judge_tokenizer = load_judge_model(judge_model_name, config)
    elif args.judge_type == 'openai':
        judge_model_name = judge_model_name or 'gpt-4o-mini'
        # Check for API key
        if not os.getenv('OPENAI_API_KEY'):
            raise ValueError("OPENAI_API_KEY environment variable is not set. Please set it before running.")
        print(f"✓ Using OpenAI API with model: {judge_model_name}")
    elif args.judge_type == 'gemini':
        judge_model_name = judge_model_name or 'gemini-pro'
        # Check for API key
        if not os.getenv('GEMINI_API_KEY'):
            raise ValueError("GEMINI_API_KEY environment variable is not set. Please set it before running.")
        print(f"✓ Using Gemini API with model: {judge_model_name}")
    
    # Load dataset
    dataset = load_tele_eval(args.eval_data, args.num_samples)
    
    # Evaluate
    evaluation_results = evaluate_models(
        base_model,
        base_tokenizer,
        fine_tuned_model,
        fine_tuned_tokenizer,
        dataset,
        args.judge_type,
        judge_model=judge_model,
        judge_tokenizer=judge_tokenizer,
        judge_model_name=judge_model_name,
        max_new_tokens=args.max_new_tokens,
        batch_size=args.batch_size
    )
    
    # Print summary
    print("\n" + "=" * 80)
    print("EVALUATION SUMMARY")
    print("=" * 80)
    print(f"Base Model LLM-Eval Score: {evaluation_results['base_llm_eval_score']:.2f}%")
    print(f"Fine-tuned Model LLM-Eval Score: {evaluation_results['fine_tuned_llm_eval_score']:.2f}%")
    print(f"Improvement: {evaluation_results['improvement']:.2f}%")
    print("=" * 80 + "\n")
    
    # Save results
    save_results(
        args.output_dir,
        args.base_model,
        args.fine_tuned_model,
        args.judge_type,
        judge_model_name,
        len(dataset),
        evaluation_results
    )


if __name__ == "__main__":
    main()

# python evaluate_llm_eval.py \
# --base-model meta-llama/Llama-3.2-1B \
# --fine-tuned-model save_model/Llama-3.2-1B_save_model_lora_2025-11-06_17-33/ \
# --judge-type openai \
# --judge-model gpt-4o-mini \
# --num-samples 100 \
# --eval-data Tele-Eval/Tele-Eval.jsonl