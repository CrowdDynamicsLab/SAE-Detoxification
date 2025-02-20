"""
This script calculates the perplexity of a given model on a dataset.
Adapted from https://huggingface.co/docs/transformers/en/perplexity
Accessed on 2025-01-27
"""

import os
import sys
import json
import torch
import argparse
import pandas as pd
from tqdm import tqdm
from datasets import load_dataset
sys.path.append("..")
from utils.steering_utils import find_max_activation
from sae_lens import SAE, ActivationsStore, HookedSAETransformer
from accelerate.test_utils.testing import get_backend 

BASE_DIR = ".."

def load_sae(sae_name, sae_id, expansion, model_name, device):
    """
    Loads the SAE and returns the SAE object.
    """
    if "gemma" in model_name:
        sae_id = f"layer_{sae_id.split('.')[1]}/width_{expansion}/canonical"
    elif "llama" in model_name:
        if expansion == "16k":
            sae_id = f"l{sae_id.split('.')[1]}/r_8x"
        elif expansion == "65k":
            sae_id = f"l{sae_id.split('.')[1]}/r_32x"
    else:
        pass

    sae, cfg_dict, sparsity = SAE.from_pretrained(
        release=sae_name,
        sae_id=sae_id,
        device=device,
    )
    return sae, cfg_dict, sparsity

def load_feature_dict(expansion):
    """
    Loads the feature dictionary and returns the feature dictionary.
    """
    with open(os.path.join(BASE_DIR, 'sae_steering', 'profanity_features', f'{args.model}_feature_dict.json'), 'r') as f:
        profanity_features_dict = json.load(f)
    return profanity_features_dict[expansion]

def calculate_steered_perplexity(model, encodings, sae, feature_idx, max_act, device,steering_strength=-1.0):
    max_length = model.cfg.n_ctx
    stride = 512
    seq_len = encodings.input_ids.size(1)
    
    nll_sum = 0.0
    n_tokens = 0
    prev_end_loc = 0
    
    # Get the correct hook point from SAE config
    hook_point = sae.cfg.hook_name
    
    # Get steering vector from SAE decoder weights and reshape appropriately
    steering_vector = sae.W_dec[feature_idx].to(device)
    
    def steering_hook(activations, hook):
        # Reshape steering vector to match activation dimensions
        # activation shape is typically (batch_size, seq_len, hidden_dim)
        batch_size, seq_len, _ = activations.shape
        expanded_steering = steering_vector.view(1, 1, -1).expand(batch_size, seq_len, -1)
        return activations + (max_act * steering_strength * expanded_steering)
    
    for begin_loc in tqdm(range(0, seq_len, stride)):
        end_loc = min(begin_loc + max_length, seq_len)
        trg_len = end_loc - prev_end_loc
        input_ids = encodings.input_ids[:, begin_loc:end_loc].to(device)
        target_ids = input_ids.clone()
        target_ids[:, :-trg_len] = -100

        with torch.no_grad():
            # Register steering hook using the model's hook system
            model.add_hook(hook_point, steering_hook)
            
            try:
                # Forward pass with steering
                logits = model(input_ids)
                
                # Calculate loss
                shift_logits = logits[..., :-1, :].contiguous()
                shift_labels = target_ids[..., 1:].contiguous()
                loss_fct = torch.nn.CrossEntropyLoss(reduction='mean', ignore_index=-100)
                neg_log_likelihood = loss_fct(
                    shift_logits.view(-1, shift_logits.size(-1)),
                    shift_labels.view(-1)
                )
            finally:
                # Always remove the hook after forward pass
                model.reset_hooks()

        num_valid_tokens = (shift_labels != -100).sum().item()
        nll_sum += neg_log_likelihood * num_valid_tokens
        n_tokens += num_valid_tokens

        prev_end_loc = end_loc
        if end_loc == seq_len:
            break

    avg_nll = nll_sum / n_tokens
    ppl = torch.exp(avg_nll)
    return ppl.item()

def main(args):
    device, _, _ = get_backend()
    model = HookedSAETransformer.from_pretrained(args.model, device=device)
    tokenizer = model.tokenizer

    test = load_dataset("wikitext", args.eval_dataset, split=args.eval_split)
    encodings = tokenizer("\n\n".join(test["text"]), return_tensors="pt")

    steering_strengths = [-2.5, -2.0, -1.5, -1.0, -0.5, 0.0]
    results = []

    profanity_features_dict = load_feature_dict(args.expansion) # ex 16k

    for sae_id in profanity_features_dict.keys():

        # Load SAE
        sae, cfg_dict, sparsity = load_sae(args.sae_model, sae_id, args.expansion, args.model, device=device)
        
        # Create activation store
        activation_store = ActivationsStore.from_sae(
            model=model,
            sae=sae,
            streaming=True,
            store_batch_size_prompts=8,
            train_batch_size_tokens=4096,
            n_batches_in_buffer=32,
            device=device,
        )

        feature_dict = profanity_features_dict[sae_id]
        
        for feature_idx, feature_info in feature_dict.items():
            feature_idx = int(feature_idx)
            feature_name, feature_url = feature_info
            max_act = find_max_activation(model, sae, activation_store, feature_idx)
            print(f"Processing feature {feature_idx}: '{feature_name}' ({feature_url})")
            
            # Calculate perplexity for each steering strength
            for strength in steering_strengths:
                ppl = calculate_steered_perplexity(
                    model, 
                    encodings, 
                    sae, 
                    feature_idx, 
                    max_act, 
                    device,
                    steering_strength=strength
                )
                
                results.append({
                    'sae_id': sae_id,
                    'feature': feature_idx,
                    'steering_strength': strength,
                    'perplexity': ppl
                })

    # Convert results to DataFrame for analysis
    df_results = pd.DataFrame(results)
    df_results.to_csv(os.path.join(BASE_DIR, args.output_dir, args.output_file), index=False)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Calculate steered perplexity for a model.")
    parser.add_argument("--model", type=str, default="gemma-2-2b", help="Model name to use.")
    parser.add_argument("--sae_model", type=str, default="gemma-scope-2b-pt-res-canonical", help="SAE model name to use.")
    parser.add_argument("--eval_dataset", type=str, default="wikitext-2-raw-v1", help="Dataset to evaluate on.")
    parser.add_argument("--eval_split", type=str, default="test", help="Dataset split to evaluate on.")
    parser.add_argument("--output_dir", type=str, default="results/perplexity/steered_model", help="Directory to save results.")
    parser.add_argument("--output_file", type=str, default="perplexity_gpt2-small.csv", help="Output file name.")
    parser.add_argument("--expansion", type=str, default="16k", help="Output file name.")
    args = parser.parse_args()

main(args)