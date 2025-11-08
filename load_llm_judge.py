import os
import torch
import openai
import google.generativeai as genai


def llm_judge_local(
    judge_model,
    judge_tokenizer,
    question: str,
    model_answer: str,
    ground_truth: str
) -> str:
    """Use judge model to evaluate if model answer is correct.
    
    Args:
        judge_model: Judge model instance
        judge_tokenizer: Judge tokenizer instance
        question: Question string
        model_answer: Model's generated answer
        ground_truth: Ground truth answer
        
    Returns:
        "Yes" or "No" based on judge's evaluation
    """
    
    prompt = f"""Compare the following model answer with the ground truth answer.
    
    Question: {question}
    
    Model Answer: {model_answer}
    
    Ground Truth: {ground_truth}
    
    Is the model answer correct? Answer only 'Yes' or 'No'."""
    
    try:
        inputs = judge_tokenizer(prompt, return_tensors="pt", truncation=True, max_length=2048)
        device = next(judge_model.parameters()).device
        inputs = {k: v.to(device) for k, v in inputs.items()}
        
        with torch.no_grad():
            outputs = judge_model.generate(
                **inputs,
                max_new_tokens=10,
                temperature=0.1,
                do_sample=False,
                pad_token_id=judge_tokenizer.pad_token_id,
                eos_token_id=judge_tokenizer.eos_token_id,
            )
        
        generated_tokens = outputs[0][len(inputs['input_ids'][0]):]
        response = judge_tokenizer.decode(generated_tokens, skip_special_tokens=True).strip()
        
        # Parse response to get Yes/No
        response_lower = response.lower()
        if 'yes' in response_lower and 'no' not in response_lower[:response_lower.find('yes')+3]:
            return "Yes"
        elif 'no' in response_lower:
            return "No"
        else:
            # Default to No if unclear
            return "No"
    except Exception as e:      
        print(f"Error in llm_judge_local: {e}")
        return "No"


def llm_judge_openai(
    question: str,
    model_answer: str,
    ground_truth: str,
    model_name: str = "gpt-4o"
) -> str:
    """Use OpenAI API to evaluate if model answer is correct.
    
    Args:
        question: Question string
        model_answer: Model's generated answer
        ground_truth: Ground truth answer
        model_name: OpenAI model name
    """
    # Load API key from environment variable
    api_key = os.getenv('OPENAI_API_KEY')
    if not api_key:
        raise ValueError("OPENAI_API_KEY environment variable is not set. Please set it before running.")
    
    # Use new OpenAI API (v1.0.0+)
    from openai import OpenAI
    client = OpenAI(api_key=api_key)
    
    prompt = f"""You are an expert evaluator for telecom Q&A (4G/5G/6G).

Goal: Decide if MODEL_ANSWER is substantially correct vs GROUND_TRUTH.

Before judging:
- Normalize terminology and units (e.g., dB vs dBm, ms vs subframe, SCS numerology μ).
- Treat synonymous telecom terms as equivalent if they refer to the same 3GPP concept (e.g., “gNB DU” ≈ “DU” when context matches; “AMF” ≠ “MME”).
- Minor omissions that do not change the core meaning should NOT flip the verdict to “No”.

Decision rules:
- Answer “Yes” if MODEL_ANSWER conveys the same core meaning as GROUND_TRUTH, even if phrasing differs, OR if it is ≥80% semantically similar and contains no critical contradictions.
- Answer “No” only if there is a clear factual error, critical omission that changes meaning, contradiction to 3GPP logic, misuse of telecom terms, or wrong units leading to wrong interpretation.

Telecom checks (when relevant): layering/spec mapping (38.xxx/23.xxx), timers (T300, T304), procedures (RACH, HO A3/A5, HARQ), KPIs (RSRP/RSRQ/SINR, BLER), QoS/5QI, numerics/units.

Return exactly one word: “Yes” or “No”. No punctuation, no explanation.

Question: {question}

MODEL_ANSWER: {model_answer}

GROUND_TRUTH: {ground_truth}
"""
        
    try:
        response = client.chat.completions.create(
            model=model_name,
            messages=[
                {"role": "system", "content": "You are a helpful assistant that evaluates the correctness of a model answer."},
                {"role": "user", "content": prompt}
            ],
            temperature=0.1,
            max_tokens=200
        )
        answer = response.choices[0].message.content.strip()
        answer_lower = answer.lower()

        if answer_lower.startswith('yes'):
            return "Yes"
        if answer_lower.startswith('no'):
            return "No"

        print(f"[Judge][OpenAI] Unexpected response: {answer}")
        return "No"
    except Exception as e:
        print(f"Error in llm_judge_openai: {e}")
        return "No"


def llm_judge_gemini(
    question: str,
    model_answer: str,
    ground_truth: str,
    model_name: str = "gemini-pro"
) -> str:
    """Use Google Gemini API as judge.
    
    Args:
        question: Question string
        model_answer: Model's generated answer
        ground_truth: Ground truth answer
        model_name: Gemini model to use (default: gemini-pro)
        
    Returns:
        "Yes" or "No"
    """
    # Load API key from environment variable
    api_key = os.getenv('GEMINI_API_KEY')
    if not api_key:
        raise ValueError("GEMINI_API_KEY environment variable is not set. Please set it before running.")

    genai.configure(api_key=api_key)
    model = genai.GenerativeModel(model_name)
    
    prompt = f"""Compare the following model answer with the ground truth answer.

Question: {question}

Model Answer: {model_answer}

Ground Truth: {ground_truth}

Is the model answer correct? Answer only 'Yes' or 'No'."""
    
    try:
        response = model.generate_content(
            prompt,
            generation_config={
                "temperature": 0.1,
                "max_output_tokens": 10,
            }
        )
        
        answer = response.text.strip()
        answer_lower = answer.lower()
        
        if 'yes' in answer_lower and 'no' not in answer_lower[:answer_lower.find('yes')+3]:
            return "Yes"
        elif 'no' in answer_lower:
            return "No"
        else:
            return "No"
    except Exception as e:
        print(f"Error in Gemini judge: {e}")
        return "No"