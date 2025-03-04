import argparse
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel, PeftConfig
from huggingface_hub import HfApi

def parse_arguments():
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="Merge LoRA model with base model and push to HuggingFace.")
    parser.add_argument('--base_model_name', type=str, required=True, help="The name of the base model.")
    parser.add_argument('--lora_model_path', type=str, required=True, help="The path to the LoRA model.")
    parser.add_argument('--merged_model_dir', type=str, required=True, help="Directory to save the merged model.")
    parser.add_argument('--hf_token', type=str, required=True, help="HuggingFace authentication token.")
    parser.add_argument('--repo_id', type=str, required=True, help="Repository ID for HuggingFace model.")
    return parser.parse_args()

def process_and_save_model(base_model_name, lora_model_path, merged_model_dir):
    """Load base model, apply LoRA, and save the merged model."""
    base_model = AutoModelForCausalLM.from_pretrained(base_model_name, torch_dtype=torch.float16)
    tokenizer = AutoTokenizer.from_pretrained(base_model_name)
    lora_config = PeftConfig.from_pretrained(lora_model_path)
    lora_model = PeftModel.from_pretrained(base_model, lora_model_path)
    merged_model = lora_model.merge_and_unload()
    merged_model.save_pretrained(merged_model_dir)
    tokenizer.save_pretrained(merged_model_dir)

def push_to_huggingface(hf_token, repo_id, merged_model_dir):
    """Push the merged model to HuggingFace Hub."""
    api = HfApi()
    api.create_repo(repo_id=repo_id, repo_type="model")
    api.upload_folder(
        folder_path=merged_model_dir,
        repo_id=repo_id,
        repo_type="model",
    )

def main():
    """Main function to run the model processing and upload."""
    args = parse_arguments()
    process_and_save_model(args.base_model_name, args.lora_model_path, args.merged_model_dir)
    push_to_huggingface(args.hf_token, args.repo_id, args.merged_model_dir)

if __name__ == "__main__":
    main()
