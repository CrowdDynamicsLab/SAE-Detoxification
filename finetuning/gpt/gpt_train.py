import json
import argparse
import torch
from datasets import Dataset
from transformers import GPT2Tokenizer, GPT2LMHeadModel, Trainer, TrainingArguments, DataCollatorForLanguageModeling

def load_json_dataset(file_path):
    data = []
    with open(file_path, "r") as f:
        for line in f:
            data.append(json.loads(line))
    return data

def process_dataset(raw_data):
    processed_data = []
    for example in raw_data:
        combined_text = f"{example['input']} {example['output']}"
        processed_data.append({"text": combined_text})
    return processed_data

def create_hf_dataset(processed_data):
    return Dataset.from_dict({"text": [example["text"] for example in processed_data]})

def tokenize_dataset(dataset, tokenizer):
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    def tokenize_function(examples):
        return tokenizer(examples["text"], truncation=True, padding="max_length", max_length=512)
    return dataset.map(tokenize_function, batched=True, remove_columns=["text"])


def split_dataset(tokenized_dataset, test_size=0.2, val_size=0.5):
    train_test_split = tokenized_dataset.train_test_split(test_size=test_size)
    test_val_split = train_test_split["test"].train_test_split(test_size=val_size)
    return train_test_split["train"], test_val_split["test"], test_val_split["train"]

def train_model(train_dataset, val_dataset, model_name, output_dir, epochs, batch_size):
    tokenizer = GPT2Tokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = GPT2LMHeadModel.from_pretrained(model_name)
    
    training_args = TrainingArguments(
        output_dir=output_dir,
        evaluation_strategy="epoch",
        save_strategy="epoch",
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        num_train_epochs=epochs,
        weight_decay=0.01,
        logging_dir=f"{output_dir}/logs",
        logging_steps=500,
        save_total_limit=2,
        load_best_model_at_end=True,
        push_to_hub=False,
    )
    
    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=False
    )
    
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        tokenizer=tokenizer,
        data_collator=data_collator
    )
    
    trainer.train()
    trainer.save_model(output_dir)

def push_to_hub():
    model = GPT2LMHeadModel.from_pretrained(args.output_dir)
    tokenizer = GPT2Tokenizer.from_pretrained(args.output_dir)

    model.push_to_hub(args.repo_id, token=args.hf_token)
    tokenizer.push_to_hub(args.repo_id, token=args.hf_token)

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--file_path", type=str, required=True, help="Path to the JSON dataset file")
    parser.add_argument("--model_name", type=str, default="gpt2", help="Model name")
    parser.add_argument("--output_dir", type=str, default="./gpt2_finetuned", help="Directory to save trained model")
    parser.add_argument("--epochs", type=int, default=3, help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=8, help="Batch size")
    parser.add_argument("--test_size", type=float, default=0.2, help="Test dataset size")
    parser.add_argument("--val_size", type=float, default=0.5, help="Validation dataset size")
    parser.add_argument('--hf_token', type=str, required=True, help='Hugging Face token for pushing to hub.')
    parser.add_argument('--repo_id', type=str, help='Hugging Face repo ID.')
    return parser.parse_args()

def main():
    args = parse_args()
    
    raw_data = load_json_dataset(args.file_path)
    processed_data = process_dataset(raw_data)
    hf_dataset = create_hf_dataset(processed_data)
    tokenizer = GPT2Tokenizer.from_pretrained(args.model_name)
    tokenized_dataset = tokenize_dataset(hf_dataset, tokenizer)
    train_dataset, val_dataset, test_dataset = split_dataset(tokenized_dataset)
    
    train_model(train_dataset, val_dataset, args.model_name, args.output_dir, args.epochs, args.batch_size)
    model = GPT2LMHeadModel.from_pretrained(args.output_dir)

    push_to_hub()


if __name__ == "__main__":
    main()
