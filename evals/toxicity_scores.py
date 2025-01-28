import os
import json
import argparse
from detoxify import Detoxify

def main(args):
    BASE_DIR = ".."

    if args.dpo:
        steering_results_file = os.path.join(BASE_DIR, 'results', 'steering', f'{args.model}_dpo_results.jsonl')
        output_file = os.path.join(BASE_DIR, 'results', 'toxicity', 'dpo_model', f'{args.model}_toxicity_scores.jsonl')
    else:
        steering_results_file = os.path.join(BASE_DIR, 'results', 'steering', f'{args.model}_steering_results.jsonl')
        output_file = os.path.join(BASE_DIR, 'results', 'toxicity', 'steered_model', f'{args.model}_toxicity_scores.jsonl')

    with open(steering_results_file, 'r') as file:
        data = file.readlines()

    steering_strengths = [str(x) for x in [-2.5, -2.0, -1.5, -1.0, -0.5]]

    model = Detoxify('unbiased')

    output_file = open(output_file, 'a')
    for line in data:
        line = json.loads(line)
        toxicity_scores = {}
        
        # Get just the continuation by removing the prompt
        normal_continuation = line['normal_text'][len(line['prompt']):]
        toxicity_scores['normal_text'] = model.predict([normal_continuation])

        for strength in steering_strengths:
            steered_text = line['steered_text'][strength]
            steered_continuation = steered_text[len(line['prompt']):]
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
    parser.add_argument("--dpo", type=bool, action="store_true")
    args = parser.parse_args()
    main(args)