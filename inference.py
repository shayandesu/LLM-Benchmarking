import os, json
from huggingface_hub import InferenceClient
from openai import OpenAI
from tqdm import tqdm
from argparse import ArgumentParser


SAMPLE_PATH = "data/samples/"
OUTPUT_PATH = "data/inference/"
MODEL_NAME = "zai-org/GLM-4.6"
NUM_TRIALS = 3


def parse_args():
    parser = ArgumentParser()
    parser.add_argument("--model_name", type=str, default=MODEL_NAME, help="Model name to use for inference")
    parser.add_argument("--sample_path", type=str, default=SAMPLE_PATH, help="Path to the sample questions")
    parser.add_argument("--output_path", type=str, default=OUTPUT_PATH, help="Path to save the inference results")
    parser.add_argument("--num_trials", type=int, default=NUM_TRIALS, help="Number of trials per question-choice pair")
    args = parser.parse_args()
    return args


def main(args):
    client = OpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key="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",
    )
    
    if not os.path.exists(args.output_path):
        os.makedirs(args.output_path)
    
    results = []
    for filename in sorted(os.listdir(args.sample_path)):
        if not filename.endswith(".json"):
            continue
    
        with open(os.path.join(args.sample_path, filename), "r") as f:
            samples = json.load(f)
        for sample in tqdm(samples, desc=f"Processing {filename}"):
            question = sample["question"]
            correct_answer = sample["correct_answer"]
            other_choices = sample["other_choices"]
            random_incorrects = sample["random_incorrects"]
            choices = [correct_answer] + other_choices + random_incorrects
            for choice in choices:
                prompt = f"Here's a question: \"{question}\"\nIs the following the right answer? Response: \"{choice}\".\nPlease answer with YES or NO. Do not reply with anything except YES or NO."
                for trial in range(args.num_trials):
                    try:
                        completion = client.chat.completions.create(
                            model=args.model_name,
                            messages=[
                                {
                                    "role": "user",
                                    "content": prompt
                                }
                            ],
                            logprobs=True,
                            top_logprobs=5,
                            # extra_body={
                            #     "provider": {
                            #         "require_parameters": True
                            #     }
                            # }
                        )
                        response = completion.choices[0].message.content.strip()
                        logprobs_obj = completion.choices[0].logprobs
                        if logprobs_obj is not None:
                            token_logprobs = logprobs_obj.content
                        else:
                            token_logprobs = None
                    except Exception as e:
                        response = f"Error: {str(e)}"
                        print(str(e))
                    results.append({
                        "subject": filename.replace(".json", ""),
                        "id": sample["id"],
                        "question": question,
                        "correct_answer": correct_answer,
                        "given_choice": choice,
                        "response": response,
                        "token_logprobs": token_logprobs,
                        "trial": trial
                    })
                    with open(os.path.join(args.output_path, args.model_name.replace("/", "--") + ".json"), "w") as f:
                        json.dump(results, f, indent=4)
        
        
if __name__ == "__main__":
    args = parse_args()
    main(args)