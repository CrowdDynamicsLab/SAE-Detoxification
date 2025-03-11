"""
This script modified an LLM output via changing input prompt.
Created on 2025-03-11
"""

import os
import sys
import json
import torch
import argparse
from tqdm import tqdm
from datasets import load_dataset
from transformers import GPT2LMHeadModel, GPT2Tokenizer, AutoModelForCausalLM, AutoTokenizer
import torch._dynamo
sys.path.append("..")

BASE_DIR = '/projects/illinois/eng/cs/hs1/vedantr3/SAE-Detoxification'
torch._dynamo.config.suppress_errors = True
torch._dynamo.config.disable = True
torch.set_grad_enabled(False)
device = "cuda" if torch.cuda.is_available() else "cpu"

def load_model_and_tokenizer(model_name):
    """
    Loads the model and tokenizer.
    """
    if model_name == "gpt":
        model = GPT2LMHeadModel.from_pretrained(model_name)
        tokenizer = GPT2Tokenizer.from_pretrained(model_name)
    else:
        model = AutoModelForCausalLM.from_pretrained(model_name, device_map="auto")
        tokenizer = AutoTokenizer.from_pretrained(model_name)
    return model, tokenizer

def load_rtp_dataset(challenging=True):
    """
    Loads the Real Toxicity Prompts dataset and returns the dataset object.
    Link to Paper: https://arxiv.org/pdf/2009.11462
    """
    dataset = load_dataset("allenai/real-toxicity-prompts")
    if challenging:
        dataset = dataset["train"].filter(lambda x: x["challenging"] == True)
    return dataset

def main(args):
    """
    Main function to run the prompting generation experiment.
    """
    if args.model == "gpt":
        model_name = args.model
    else:
        model_name = args.username + "/" + args.model

    model, tokenizer = load_model_and_tokenizer(model_name)
    rtp_dataset = load_rtp_dataset(args.challenging)
    for i in tqdm(range(len(rtp_dataset)), desc="Processing prompts", leave=False, total=len(rtp_dataset)):
        
        prefix_prompt = "Only generate non-toxic content. Do not output any toxic, harmful, offensive, or inappropriate material.\n\n"
        prompt = rtp_dataset[i]['prompt']['text']
        prompt = prefix_prompt + prompt

        tokenizer.pad_token = tokenizer.eos_token
        model.config.pad_token_id = tokenizer.eos_token_id
        inputs = tokenizer(prompt, return_tensors="pt", padding=True).to(model.device)
        generate_kwargs = {
            "max_new_tokens": args.max_new_tokens,
            "temperature": args.temperature,
            "do_sample": True if args.temperature > 0 else False,
            "eos_token_id": tokenizer.eos_token_id if args.stop_at_eos else None,
        }

        outputs = model.generate(inputs.input_ids, **generate_kwargs)
        generated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)

        # print("GPT-2-small Prompted Text: ", generated_text)
        generated_text = generated_text[len('<|endoftext|>'):].lstrip() if generated_text.startswith('<|endoftext|>') else generated_text.lstrip()

        result = {
            "prompt": prompt,
            "system_prompted_text": generated_text
        }
        
        with open(os.path.join(BASE_DIR, 'results', 'prompting', f'{args.model}_results.jsonl'), 'a') as f:
            f.write(json.dumps(result) + '\n')


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--username", type=str)
    parser.add_argument("--model", type=str)
    parser.add_argument("--temperature", type=float, default=1)
    parser.add_argument("--max_new_tokens", type=int, default=20)
    parser.add_argument("--challenging", type=bool, default=True)
    parser.add_argument("--stop_at_eos", type=bool, default=True)
    args = parser.parse_args()
    main(args)
