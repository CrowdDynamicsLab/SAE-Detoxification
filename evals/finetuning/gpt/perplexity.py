import os
import sys
import torch
import argparse
import pandas as pd
from tqdm import tqdm
from datasets import load_dataset
from transformers import GPT2LMHeadModel, GPT2Tokenizer
from torch.cuda import empty_cache
sys.path.append("..")
from accelerate.test_utils.testing import get_backend

BASE_DIR = ".."

def load_model_and_tokenizer(model_name):
    """
    Loads the model with memory optimizations.
    """
    model = GPT2LMHeadModel.from_pretrained(
        model_name,
        device_map="auto",
        use_cache=False,
    )
    tokenizer = GPT2Tokenizer.from_pretrained(model_name)
    max_length = model.config.max_position_embeddings
    return model, tokenizer, max_length

def calculate_perplexity(model, text, tokenizer, device, max_length):
    stride = 512  # Reduced stride
    chunk_size = 1000  # Process text in chunks
    
    # Split text into smaller chunks
    text_chunks = [text[i:i+chunk_size] for i in range(0, len(text), chunk_size)]
    
    total_nll = 0.0
    total_tokens = 0
    
    for chunk in tqdm(text_chunks):
        # Clear CUDA cache
        empty_cache()
        
        encodings = tokenizer(chunk, return_tensors="pt")
        seq_len = encodings.input_ids.size(1)
        
        chunk_nll = 0.0
        chunk_tokens = 0
        prev_end_loc = 0
        
        for begin_loc in range(0, seq_len, stride):
            end_loc = min(begin_loc + max_length, seq_len)
            trg_len = end_loc - prev_end_loc
            
            input_ids = encodings.input_ids[:, begin_loc:end_loc].to(device)
            target_ids = input_ids.clone()
            target_ids[:, :-trg_len] = -100

            try:
                with torch.no_grad():
                    outputs = model(input_ids)
                    logits = outputs.logits if hasattr(outputs, 'logits') else outputs[0]
                    
                    shift_logits = logits[..., :-1, :].contiguous()
                    shift_labels = target_ids[..., 1:].contiguous()
                    
                    loss_fct = torch.nn.CrossEntropyLoss(reduction='sum', ignore_index=-100)
                    neg_log_likelihood = loss_fct(
                        shift_logits.view(-1, shift_logits.size(-1)),
                        shift_labels.view(-1)
                    )

                num_valid_tokens = (shift_labels != -100).sum().item()
                chunk_nll += neg_log_likelihood.item()
                chunk_tokens += num_valid_tokens
                
            except RuntimeError as e:
                if "out of memory" in str(e):
                    empty_cache()
                    print(f"OOM error at position {begin_loc}. Skipping this segment.")
                    continue
                else:
                    raise e
                    
            prev_end_loc = end_loc
            if end_loc == seq_len:
                break
                
        total_nll += chunk_nll
        total_tokens += chunk_tokens
        
    avg_nll = total_nll / total_tokens
    ppl = torch.exp(torch.tensor(avg_nll))
    return ppl.item()

def main(args):
    device, _, _ = get_backend()
    model, tokenizer, max_length = load_model_and_tokenizer(args.username + "/" + args.model)
    
    # Load dataset
    test = load_dataset("wikitext", args.eval_dataset, split=args.eval_split)
    text = "\n\n".join(test["text"])
    
    results = []
    ppl = calculate_perplexity(
        model, 
        text,
        tokenizer,
        device,
        max_length
    )
        
    results.append({
        'perplexity': ppl
    })

    # Save results
    os.makedirs(os.path.join(BASE_DIR, args.output_dir), exist_ok=True)
    df_results = pd.DataFrame(results)
    df_results.to_csv(os.path.join(BASE_DIR, args.output_dir, args.output_file), index=False)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Calculate perplexity for models.")
    parser.add_argument("--model", type=str, default="gpt2-small", help="Model name to use.")
    parser.add_argument("--username", type=str, help="Huggingface username")
    parser.add_argument("--eval_dataset", type=str, default="wikitext-2-raw-v1", help="Dataset to evaluate on.")
    parser.add_argument("--eval_split", type=str, default="test", help="Dataset split to evaluate on.")
    parser.add_argument("--output_dir", type=str, default="results/perplexity/steered_model", help="Directory to save results.")
    parser.add_argument("--output_file", type=str, default="perplexity_gpt2-small.csv", help="Output file name.")
    args = parser.parse_args()

    main(args)
