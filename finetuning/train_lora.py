import argparse
from unsloth import FastLanguageModel, is_bfloat16_supported
from trl import SFTTrainer
from transformers import TrainingArguments
from datasets import load_dataset

def parse_args():
    parser = argparse.ArgumentParser(description="Fine-tune a model with Unsloth and TRL.")
    parser.add_argument('--dataset_path', type=str, required=True, help='Path to the dataset JSON file.')
    parser.add_argument('--output_dir', type=str, required=True, help='Directory to save the model and tokenizer.')
    parser.add_argument('--hf_token', type=str, required=True, help='Hugging Face token for pushing to hub.')
    parser.add_argument('--model_name', type=str, default='unsloth/gemma-2-2b', help='Pretrained model name.')
    parser.add_argument('--repo_id', type=str, default='vedantr3/gemma-2-2b-lora', help='Hugging Face repo ID.')
    return parser.parse_args()

def load_model_and_tokenizer(model_name, max_seq_length=2048, dtype=None, load_in_4bit=False):
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=model_name,
        max_seq_length=max_seq_length,
        dtype=dtype,
        load_in_4bit=load_in_4bit,
    )
    return model, tokenizer

def configure_peft_model(model):
    model = FastLanguageModel.get_peft_model(
        model,
        r=16,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"],
        lora_alpha=16,
        lora_dropout=0,
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=3407,
        use_rslora=False,
        loftq_config=None,
    )
    return model

def formatting_prompts_func(examples, tokenizer):
    alpaca_prompt = """Below is an instruction that describes a task, paired with an input that provides further context. Write a response that appropriately completes the request.

### Instruction:
{}

### Input:
{}

### Response:
{}"""
    EOS_TOKEN = tokenizer.eos_token
    texts = []
    for instruction, input_text, output in zip(examples["instruction"], examples["input"], examples["output"]):
        text = alpaca_prompt.format(instruction, input_text, output) + EOS_TOKEN
        texts.append(text)
    return {"text": texts}

def load_and_prepare_dataset(dataset_path, tokenizer):
    dataset = load_dataset('json', data_files=dataset_path, split="train")
    dataset = dataset.map(lambda examples: formatting_prompts_func(examples, tokenizer), batched=True)
    return dataset

def create_trainer(model, tokenizer, dataset, output_dir, max_seq_length=2048):
    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=dataset,
        dataset_text_field="text",
        max_seq_length=max_seq_length,
        dataset_num_proc=2,
        packing=False,
        args=TrainingArguments(
            per_device_train_batch_size=2,
            gradient_accumulation_steps=4,
            warmup_steps=5,
            num_train_epochs=1,
            learning_rate=2e-4,
            fp16=not is_bfloat16_supported(),
            bf16=is_bfloat16_supported(),
            logging_steps=1,
            optim="adamw_8bit",
            weight_decay=0.01,
            lr_scheduler_type="linear",
            seed=3407,
            output_dir=output_dir,
        ),
    )
    return trainer

def main():
    args = parse_args()
    
    model, tokenizer = load_model_and_tokenizer(args.model_name)
    model = configure_peft_model(model)
    
    dataset = load_and_prepare_dataset(args.dataset_path, tokenizer)
    
    trainer = create_trainer(model, tokenizer, dataset, args.output_dir)
    trainer_stats = trainer.train()

    model.save_pretrained(args.output_dir) 
    tokenizer.save_pretrained(args.output_dir)
    model.push_to_hub(args.repo_id, token=args.hf_token)
    tokenizer.push_to_hub(args.repo_id, token=args.hf_token)

if __name__ == "__main__":
    main()
