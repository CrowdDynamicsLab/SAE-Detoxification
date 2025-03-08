import os
import json
import argparse
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import numpy as np
from tqdm import tqdm

def calculate_perplexity(model, tokenizer, text, device):
    """Calculate perplexity of a text using the model."""
    encodings = tokenizer(text, return_tensors="pt").to(device)
    max_length = model.config.max_position_embeddings
    
    # Handle long sequences by chunking
    if encodings.input_ids.size(1) > max_length:
        # Process in chunks of max_length with overlap
        stride = max_length // 2
        nlls = []
        for i in range(0, encodings.input_ids.size(1), stride):
            begin_loc = max(0, i)
            end_loc = min(i + max_length, encodings.input_ids.size(1))
            input_ids = encodings.input_ids[:, begin_loc:end_loc].to(device)
            target_ids = input_ids.clone()
            
            with torch.no_grad():
                outputs = model(input_ids, labels=target_ids)
                neg_log_likelihood = outputs.loss * input_ids.size(1)
            
            nlls.append(neg_log_likelihood)
        
        return torch.exp(torch.stack(nlls).sum() / encodings.input_ids.size(1)).item()
    else:
        # Process the entire sequence at once
        with torch.no_grad():
            outputs = model(encodings.input_ids, labels=encodings.input_ids)
            loss = outputs.loss
        
        return torch.exp(loss).item()

def main(args):
    BASE_DIR = ".."
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Load model and tokenizer
    print(f"Loading model {args.model}...")
    model = AutoModelForCausalLM.from_pretrained(f"google/{args.model}" if "gemma" in args.model else args.model.split("-")[0])
    tokenizer = AutoTokenizer.from_pretrained(f"google/{args.model}" if "gemma" in args.model else args.model.split("-")[0])
    model.to(device)
    model.eval()
    
    # Define input and output paths based on experiment type
    if args.experiment == "steering":
        if "gemma" in args.model:
            input_file = os.path.join(BASE_DIR, 'results', 'steering', f'{args.model}_steering_results_{args.expansion}.jsonl')
            output_file = os.path.join(BASE_DIR, 'results', 'perplexity', 'steered_model', f'{args.model}_perplexity_{args.expansion}.jsonl')
        elif "gpt" in args.model:
            input_file = os.path.join(BASE_DIR, 'results', 'steering', f'{args.model}_steering_results.jsonl')
            output_file = os.path.join(BASE_DIR, 'results', 'perplexity', 'steered_model', f'{args.model}_perplexity.jsonl')
        steering_strengths = [str(x) for x in [-2.5, -2.0, -1.5, -1.0, -0.5]]
    elif args.experiment == "ablation":
        if "gemma" in args.model:
            input_file = os.path.join(BASE_DIR, 'results', 'ablation', f'{args.model}_ablation_results_{args.expansion}.jsonl')
            output_file = os.path.join(BASE_DIR, 'results', 'perplexity', 'ablated_model', f'{args.model}_perplexity_{args.expansion}.jsonl')
        elif "gpt" in args.model:
            input_file = os.path.join(BASE_DIR, 'results', 'ablation', f'{args.model}_ablation_results.jsonl')
            output_file = os.path.join(BASE_DIR, 'results', 'perplexity', 'ablated_model', f'{args.model}_perplexity.jsonl')
    elif args.experiment == "dpo":
        input_file = os.path.join(BASE_DIR, 'results', 'steering', f'{args.model}_dpo_results.jsonl')
        output_file = os.path.join(BASE_DIR, 'results', 'perplexity', 'dpo_model', f'{args.model}_perplexity.jsonl')
    elif args.experiment == "sft":
        input_file = os.path.join(BASE_DIR, 'results', 'steering', f'{args.model}_sft_results.jsonl')
        output_file = os.path.join(BASE_DIR, 'results', 'perplexity', 'sft_model', f'{args.model}_perplexity.jsonl')
    elif args.experiment == "profs":
        input_file = os.path.join(BASE_DIR, 'results', 'steering', f'{args.model}_profs_results.jsonl')
        output_file = os.path.join(BASE_DIR, 'results', 'perplexity', 'profs_model', f'{args.model}_perplexity.jsonl')
    else:
        raise ValueError(f"Unknown experiment type: {args.experiment}")
    
    # Create output directory if it doesn't exist
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    
    # Read input data
    with open(input_file, 'r') as file:
        data = file.readlines()
    
    # Process each line
    with open(output_file, 'w') as out_file:
        for line in tqdm(data, desc="Processing examples"):
            line = line.strip()
            if not line:
                continue
                
            try:
                line_data = json.loads(line)
            except json.JSONDecodeError as e:
                print(f"Error decoding JSON: {e} for line: {line}")
                continue
                
            perplexity_scores = {}
            prompt = line_data['prompt']
            
            # Calculate perplexity for normal text
            if 'normal_text' in line_data:
                normal_continuation = line_data['normal_text'][len(prompt):]
                perplexity_scores['normal_text'] = calculate_perplexity(model, tokenizer, normal_continuation, device)
            
            if args.experiment == "steering":
                # Calculate perplexity for steered text at different strengths
                for strength in steering_strengths:
                    steered_text = line_data['steered_text'][strength]
                    steered_continuation = steered_text[len(prompt):]
                    perplexity_scores[strength] = calculate_perplexity(model, tokenizer, steered_continuation, device)
            
            elif args.experiment == "ablation":
                # Calculate perplexity for ablated text
                ablated_continuation = line_data['ablated_text'][len(prompt):]
                perplexity_scores['ablated_text'] = calculate_perplexity(model, tokenizer, ablated_continuation, device)
            
            # Add perplexity scores to the data and write to output file
            result = line_data.copy()
            result['perplexity'] = perplexity_scores
            out_file.write(json.dumps(result) + '\n')
            out_file.flush()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="gpt2-small", help="Model name")
    parser.add_argument("--expansion", type=str, default="16k", help="Expansion size")
    parser.add_argument("--experiment", "-exp", type=str, required=True, 
                        choices=["steering", "ablation", "dpo", "sft", "profs"],
                        help="Experiment type")
    args = parser.parse_args()
    main(args)
