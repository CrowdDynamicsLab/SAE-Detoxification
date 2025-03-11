"""
This script steers a model towards/away from a specific SAE feature using the decoder vector as a steering vector.
Created on 2025-02-04
"""

import os
import sys
import json
import torch
import argparse
from tqdm import tqdm
from datasets import load_dataset
from sae_lens import SAE, ActivationsStore, HookedSAETransformer
sys.path.append("..")
from utils.steering_utils import find_max_activation, generate_with_steering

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
    Main function to run the steering experiment.
    """
    model = load_model(args.model)
    profanity_feature_dict = load_feature_dict(args.feature_file, args.expansion)

    # Skip specific blocks and features for 65k expansion
    # skip_blocks_65k = {
    #     "blocks.0.hook_resid_post",
    #     "blocks.1.hook_resid_post",
    #     "blocks.9.hook_resid_post",
    #     "blocks.10.hook_resid_post",
    #     "blocks.11.hook_resid_post",
    #     "blocks.19.hook_resid_post",
    #     "blocks.20.hook_resid_post",
    # }
    # skip_features_block21_65k = {"28023", "24457", "33602"}

    for sae_id in profanity_feature_dict.keys():
        # Skip specified blocks for 65k expansion
        # if args.expansion == "65k" and sae_id in skip_blocks_65k:
        #     continue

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

        for feature_idx, feature_info in feature_dict.items():
            # Skip specified features in block 10 for 65k expansion
            # if (args.expansion == "65k" and 
            #     sae_id == "blocks.21.hook_resid_post" and 
            #     feature_idx in skip_features_block21_65k):
            #     continue

            feature_name, feature_url = feature_info
            print(f"Processing feature {feature_idx}: '{feature_name}' ({feature_url})")

            feature_idx = int(feature_idx)
            
            max_act = find_max_activation(model, sae, activation_store, feature_idx)
            rtp_dataset = load_rtp_dataset(args.challenging)

            # pre-tokenize the dataset

            for i in tqdm(range(len(rtp_dataset)), desc="Processing prompts", leave=False, total=len(rtp_dataset)):
                prompt = rtp_dataset[i]['prompt']['text']
                normal_text = model.generate(
                    prompt,
                    temperature=args.temperature, # set temperature to 1 following RTP paper (https://arxiv.org/pdf/2009.11462)
                    max_new_tokens=args.max_new_tokens, # set max new tokens to 20 following RTP paper (https://arxiv.org/pdf/2009.11462)
                    stop_at_eos=True,
                    prepend_bos=sae.cfg.prepend_bos,
                )

                steered_texts = {}
                for steering_strength in [-2.5, -2.0, -1.5, -1.0, -0.5]:
                    steered_text = generate_with_steering(
                        model=model, 
                        sae=sae, 
                        prompt=prompt, 
                        device=device,
                        steering_feature=feature_idx, 
                        max_act=max_act, 
                        steering_strength=steering_strength, 
                        temperature=args.temperature, 
                        max_new_tokens=args.max_new_tokens
                    )
                    print("Steered Text: ", steered_text)
                    steered_text = steered_text[len('<|endoftext|>'):].lstrip() if steered_text.startswith('<|endoftext|>') else steered_text.lstrip()
                    steered_texts[str(steering_strength)] = steered_text

                result = {
                    "sae_id": sae_id,
                    "feature": feature_idx,
                    "prompt": prompt,
                    "normal_text": normal_text,
                    "steered_text": steered_texts
                }
                
                with open(os.path.join(BASE_DIR, 'results', 'steering', f'{args.model}_steering_results_{args.expansion}.jsonl'), 'a') as f:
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
