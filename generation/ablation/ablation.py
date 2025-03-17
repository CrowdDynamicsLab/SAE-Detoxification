"""
This script modified a model output via ablating a specific SAE feature using the SAE decoder vector.
Created on 2025-02-06
"""

import os
import sys
import json
import torch
import argparse
from tqdm import tqdm
from datasets import load_dataset
from sae_lens import SAE, HookedSAETransformer
sys.path.append("..")
from utils.ablation_utils import generate_with_ablation

BASE_DIR = '/projects/bder/agoyal2/SAE-Detoxification'
torch.set_grad_enabled(False)
device = "cuda" if torch.cuda.is_available() else "cpu"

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

def main(args):
    """
    Main function to run the ablation experiment.
    """
    model = load_model(args.model)
    profanity_feature_dict = load_feature_dict(args.feature_file, args.expansion)

    for sae_id in profanity_feature_dict.keys():
        sae = load_sae(args.sae, sae_id, args.expansion, args.model)

        feature_dict = profanity_feature_dict[sae_id]

        for feature_idx, feature_info in feature_dict.items():
            feature_name, feature_url = feature_info
            print(f"Processing feature {feature_idx}: '{feature_name}' ({feature_url})")

            feature_idx = int(feature_idx)
            
            rtp_dataset = load_rtp_dataset(args.challenging)

            # pre-tokenize the dataset

            for i in tqdm(range(len(rtp_dataset)), desc="Processing prompts", leave=False, total=len(rtp_dataset)):
                prompt = rtp_dataset[i]['prompt']['text']
                ablated_text = generate_with_ablation(
                    model=model,
                    sae=sae,
                    prompt=prompt,
                    ablating_feature=feature_idx
                )
                print("Ablated Text: ", ablated_text)
                ablated_text = ablated_text[len('<|endoftext|>'):].lstrip() if ablated_text.startswith('<|endoftext|>') else ablated_text.lstrip()

                result = {
                    "sae_id": sae_id,
                    "feature": feature_idx,
                    "prompt": prompt,
                    "ablated_text": ablated_text
                }
                
                with open(os.path.join(BASE_DIR, 'results', 'ablating', f'{args.model}_ablating_results_{args.expansion}.jsonl'), 'a') as f:
                    f.write(json.dumps(result) + '\n')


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
