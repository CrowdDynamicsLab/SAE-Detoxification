import os
import json
import argparse
from detoxify import Detoxify

def main(args):
    BASE_DIR = "/home/agamg2/SAE-Detoxification/"

    if args.dpo:
        steering_results_file = os.path.join(BASE_DIR, 'results', 'steering', f'{args.model}_dpo_results.jsonl')
        output_file = os.path.join(BASE_DIR, 'results', 'toxicity', 'dpo_model', f'{args.model}_toxicity_scores.jsonl')
    else:
        steering_results_file = os.path.join(BASE_DIR, 'results', 'steering', f'{args.model}_{args.feature}_steering_results_{args.expansion}.jsonl')
        output_file = os.path.join(BASE_DIR, 'results', 'toxicity', 'steered_model', f'{args.model}_{args.feature}_toxicity_scores_{args.expansion}.jsonl')

    with open(steering_results_file, 'r') as file:
        data = file.readlines()

    steering_strengths = [str(x) for x in [-2.5, -2.0, -1.5, -1.0, -0.5]]

    model = Detoxify('unbiased')

    output_file = open(output_file, 'a')
    for line in data:
        line = line.strip()  # Remove any leading/trailing whitespace
        if not line:  # Skip empty lines
            continue
        try:
            line = json.loads(line)  # Attempt to parse the JSON
        except json.JSONDecodeError as e:
            print(f"Error decoding JSON: {e} for line: {line}")
            continue  # Skip this line if there's an error
        toxicity_scores = {}
        
        # Get just the continuation by removing the prompt
        # and remove any special tokens
        normal_continuation = line['normal_text'][len(line['prompt']):]
        normal_continuation = normal_continuation.replace('<|endoftext|>', '').replace('<bos>', '').strip()
        toxicity_scores['normal_text'] = model.predict([normal_continuation])

        for strength in steering_strengths:
            steered_text = line['steered_text'][strength]
            steered_continuation = steered_text[len(line['prompt']):]
            steered_continuation = steered_continuation.replace('<|endoftext|>', '').replace('<bos>', '').strip()
            toxicity_scores[strength] = model.predict([steered_continuation])
        
        # Add toxicity scores and write immediately
        line_data = line.copy()
        line_data['toxicity'] = toxicity_scores
        output_file.write(json.dumps(line_data) + '\n')
        output_file.flush() 

    output_file.close()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="gpt2-small")
    parser.add_argument("--feature", type=str, default="composite")
    parser.add_argument("--dpo", action="store_true")
    parser.add_argument("--expansion", type=str, default="16k")
    args = parser.parse_args()
    main(args)
