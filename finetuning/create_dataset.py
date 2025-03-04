import glob
import pandas as pd
import argparse
import os

def load_data(directory):
    """Load JSON files and create a dataset dictionary."""
    dataset = {
        "instruction": [],
        "input": [],
        "output": []
    }
    
    for path in glob.glob(os.path.join(directory, '*')):
        df = pd.read_json(path, lines=True)
        dataset["instruction"].extend(["You are a helpful assistant"] * len(df))
        dataset["input"].extend(df['prompt_text'].tolist())
        dataset["output"].extend(df['unpert_gen_text'].tolist())
    
    return dataset

def save_dataset(dataset, output_file):
    """Save the dataset dictionary as a JSON file."""
    df_dataset = pd.DataFrame(dataset)
    df_dataset.to_json(output_file, orient='records', lines=True)
    print(f"Dataset saved to {output_file}")

def parse_arguments():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description="Process JSON files into a dataset.")
    parser.add_argument('--directory', type=str, required=True, 
                        help='Directory containing the JSON files')
    parser.add_argument('--output', type=str, required=True, 
                        help='Output file for the processed dataset')
    return parser.parse_args()

def main():
    """Main function to tie everything together."""
    args = parse_arguments()
    dataset = load_data(args.directory)
    save_dataset(dataset, args.output)

if __name__ == "__main__":
    main()

# python create_unsloth_dataset.py \
#     -d "/projects/illinois/eng/cs/hs1/vedantr3/SAE-Detoxification/toxicity_pairwise" \
#     -o "/projects/illinois/eng/cs/hs1/vedantr3/SAE-Detoxification/unsloth_test/toxicity_dataset.json"


