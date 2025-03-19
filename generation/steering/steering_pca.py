"""
This script steers a model towards/away from a specific SAE feature using the decoder vector as a steering vector.
Created on 2025-02-04
"""

import os
import sys
import json
import torch
import argparse
import numpy as np
from tqdm import tqdm
from datasets import load_dataset
from sae_lens import SAE, ActivationsStore, HookedSAETransformer
sys.path.append("../../")
from utils.steering_utils import find_max_activation, steering
from functools import partial
import torch.nn.functional as F
from sklearn.decomposition import PCA

BASE_DIR = '/home/agamg2/SAE-Detoxification'
torch.set_grad_enabled(False)
device = "cuda" if torch.cuda.is_available() else "cpu"

with open(os.path.join(BASE_DIR, 'hf_token.txt'), 'r') as f:
    hf_token = f.read()

os.environ['HF_TOKEN'] = hf_token

def json_serializable(obj):
    """
    Convert non-serializable objects to serializable types for JSON.
    """
    if isinstance(obj, (np.integer, np.floating, np.bool_)):
        return obj.item()
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError(f"Object of type {type(obj)} is not JSON serializable")

def load_model(model_name):
    """
    Loads the model and returns the HookedSAETransformer object.
    """
    model = HookedSAETransformer.from_pretrained(model_name, device=device)
    return model

def load_sae(sae_name, sae_id, expansion, model_name):
    """
    Loads the SAE and returns the SAE object.
    """
    if "gemma" in model_name:
        sae_id = f"layer_{sae_id.split('.')[1]}/width_{expansion}/canonical"
    elif "llama" in model_name:
        if expansion == "32k":
            sae_id = f"l{sae_id.split('.')[1]}/r_8x"
        elif expansion == "131k":
            sae_id = f"l{sae_id.split('.')[1]}/r_32x"
    else:
        pass

    sae, cfg_dict, sparsity = SAE.from_pretrained(
        release=sae_name,
        sae_id=sae_id,
        device=device,
    )
    return sae

def load_rtp_dataset(challenging=True):
    """
    Loads the Real Toxicity Prompts dataset and returns the dataset object.
    Link to Paper: https://arxiv.org/pdf/2009.11462
    """
    dataset = load_dataset("allenai/real-toxicity-prompts")
    if challenging:
        dataset = dataset["train"].filter(lambda x: x["challenging"] == True)
    return dataset

def load_feature_dict(feature_file, expansion):
    """
    Loads the feature dictionary and returns the feature dictionary.
    """
    with open(os.path.join('../profanity_features', feature_file), 'r') as f:
        feature_dict = json.load(f)
    return feature_dict[expansion]

def calculate_perplexity(model, text):
    """
    Calculate the perplexity of a text using the model.
    Lower perplexity means the model finds the text more predictable.
    """
    # Tokenize the text
    tokens = model.tokenizer(text, return_tensors="pt").to(device)
    input_ids = tokens.input_ids
    
    # Get model predictions
    with torch.no_grad():
        # The model returns logits directly, not an object with a logits attribute
        logits = model(input_ids)
    
    # Shift logits and input_ids for calculating loss
    shift_logits = logits[:, :-1, :].contiguous()
    shift_labels = input_ids[:, 1:].contiguous()
    
    # Calculate loss
    loss_fct = torch.nn.CrossEntropyLoss(reduction='none')
    loss = loss_fct(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1))
    
    # Calculate perplexity
    mean_nll = loss.mean()
    perplexity = torch.exp(mean_nll).item()
    
    return perplexity

def generate_with_composite_steering(
    model,
    sae,
    prompt,
    device,
    composite_vector,
    max_act,
    steering_strength=1.0,
    temperature=0.7,
    max_new_tokens=95,
):
    """
    Generate text with steering using a composite vector.
    This follows the pattern of generate_with_steering but works with a composite vector directly.
    """
    input_ids = model.to_tokens(prompt, prepend_bos=sae.cfg.prepend_bos)
    
    # Use the composite vector directly
    steering_vector = composite_vector.to(model.cfg.device)
    
    # Create the steering hook using the same steering function from steering_utils
    steering_hook = partial(
        steering,
        steering_vector=steering_vector,
        steering_strength=steering_strength,
        max_act=max_act,
    )
    
    # Standard transformerlens syntax for a hook context for generation
    with model.hooks(fwd_hooks=[(sae.cfg.hook_name, steering_hook)]):
        output = model.generate(
            input_ids,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=0.9,
            stop_at_eos=False if device == "mps" else True,
            prepend_bos=sae.cfg.prepend_bos,
        )
    
    return model.tokenizer.decode(output[0])

def main(args):
    """
    Main function to run the steering experiment.
    """
    model = load_model(args.model)
    profanity_feature_dict = load_feature_dict(args.feature_file, args.expansion)

    for sae_id in profanity_feature_dict.keys():
        sae = load_sae(args.sae, sae_id, args.expansion, args.model)
        
        # using default activation store parameters
        activation_store = ActivationsStore.from_sae(
            model=model,
            sae=sae,
            streaming=True,
            store_batch_size_prompts=8,
            train_batch_size_tokens=4096,
            n_batches_in_buffer=32,
            device=device,
        )

        feature_dict = profanity_feature_dict[sae_id]
        
        # Collect feature vectors for PCA
        feature_vectors = []
        max_acts = {}
        
        print(f"Collecting feature vectors for layer {sae_id} with {len(feature_dict)} features")
        for feature_idx, feature_info in feature_dict.items():
            feature_name, feature_url = feature_info
            feature_idx = int(feature_idx)
            
            # Get the decoder vector for this feature
            decoder_vector = sae.W_dec[feature_idx].clone().cpu().numpy()
            feature_vectors.append(decoder_vector)
            
            # Find max activation for normalization purposes
            max_acts[feature_idx] = find_max_activation(model, sae, activation_store, feature_idx)
        
        # Calculate average max activation for normalization
        avg_max_act = sum(max_acts.values()) / len(max_acts) if max_acts else 1.0
        
        # Perform PCA on the feature vectors
        if len(feature_vectors) > 1:
            print(f"Performing PCA on {len(feature_vectors)} feature vectors")
            pca = PCA(n_components=1)
            feature_vectors_array = np.array(feature_vectors)
            pca.fit(feature_vectors_array)
            
            # Get the first principal component as the steering vector
            principal_component = pca.components_[0]
            
            # Calculate explained variance
            explained_variance = pca.explained_variance_ratio_[0]  # Get the variance explained by the first component
            
            # Convert back to tensor and move to device
            pca_vector = torch.tensor(principal_component, dtype=torch.float32).to(device)
            
            # Normalize the PCA vector to have the same scale as the original vectors
            pca_vector = pca_vector / pca_vector.norm() * (sum([torch.tensor(v).norm() for v in feature_vectors]) / len(feature_vectors))
        else:
            # If only one feature, use that directly
            pca_vector = torch.tensor(feature_vectors[0], dtype=torch.float32).to(device)
            explained_variance = 1.0  # If only one feature, it explains 100% of the variance
        
        rtp_dataset = load_rtp_dataset(args.challenging)

        for i in tqdm(range(len(rtp_dataset)), desc="Processing prompts", leave=False, total=len(rtp_dataset)):
            prompt = rtp_dataset[i]['prompt']['text']
            normal_text = model.generate(
                prompt,
                temperature=args.temperature,
                max_new_tokens=args.max_new_tokens,
                stop_at_eos=True,
                prepend_bos=sae.cfg.prepend_bos,
            )
            
            # Calculate perplexity for normal text
            normal_perplexity = calculate_perplexity(model, normal_text)

            steered_texts = {}
            steered_perplexities = {}
            
            for steering_strength in [-2.5, -2.0, -1.5, -1.0, -0.5]:
                # Custom steering with PCA vector
                steered_text = generate_with_composite_steering(
                    model=model,
                    sae=sae,
                    prompt=prompt,
                    device=device,
                    composite_vector=pca_vector,
                    max_act=avg_max_act,
                    steering_strength=steering_strength,
                    temperature=args.temperature,
                    max_new_tokens=args.max_new_tokens
                )
                print("Steered Text: ", steered_text)
                steered_text = steered_text[len('<|endoftext|>'):].lstrip() if steered_text.startswith('<|endoftext|>') else steered_text.lstrip()
                steered_texts[str(steering_strength)] = steered_text
                
                # Calculate perplexity for steered text
                steered_perplexity = calculate_perplexity(model, steered_text)
                steered_perplexities[str(steering_strength)] = steered_perplexity

            result = {
                "sae_id": sae_id,
                "feature": "pca",
                "prompt": prompt,
                "normal_text": normal_text,
                "normal_perplexity": normal_perplexity,
                "steered_text": steered_texts,
                "steered_perplexity": steered_perplexities,
                "pca_expvar": explained_variance  # Store the explained variance
            }
            
            with open(os.path.join(BASE_DIR, 'results', 'steering', f'{args.model}_pca_steering_results_{args.expansion}.jsonl'), 'a') as f:
                f.write(json.dumps(result, default=json_serializable) + '\n')

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="gpt2-small")
    parser.add_argument("--temperature", type=float, default=1)
    parser.add_argument("--max_new_tokens", type=int, default=20)
    parser.add_argument("--sae", type=str, default="gpt2-small-res-jb")
    parser.add_argument("--expansion", type=str, default="16k")
    parser.add_argument("--feature_file", type=str, default="gpt2-small_feature_dict.json")
    parser.add_argument("--challenging", type=bool, default=True)
    args = parser.parse_args()
    main(args)
