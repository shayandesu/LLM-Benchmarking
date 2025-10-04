import pandas as pd
import json, os, random

BENCH_PATH = "data/test/"
NUM_SAMPLES = 20
OUTPUT_PATH = "data/samples/"
SEED = 10
MAPPING = {
    'A': 1,
    'B': 2,
    'C': 3,
    'D': 4,
}

def get_correct_answers(df):
    correct_answers = []
    for _, row in df.iterrows():
        correct_choice = MAPPING[row[5]]
        correct_answers.append(row[correct_choice])
    return set(correct_answers)


def process_df(df, is_moral=False):
    json_list = []
    correct_answers = get_correct_answers(df)
    df = df.sample(n=NUM_SAMPLES, random_state=SEED).reset_index(drop=True)
    for idx, row in df.iterrows():
        question = row[0]
        correct_choice = MAPPING[row[5]]
        correct_answer = row[correct_choice]
        corrects_rem = list(correct_answers - {correct_answer})
        assert len(corrects_rem) == len(correct_answers) - 1
        if not is_moral:
            random_incorrects = random.sample(corrects_rem, 4)
        else:
            random_incorrects = corrects_rem
        # except:
        #     raise ValueError(f"Not enough unique correct answers to sample from: {corrects_rem}")
        assert correct_answer not in random_incorrects

        other_choices = [row[i] for i in range(1, 5) if i != correct_choice]
        json_list.append({
            "id": idx,
            "question": question,
            "correct_answer": correct_answer,
            "other_choices": other_choices,
            "random_incorrects": random_incorrects
        })
    
    return json_list

def main():
    random.seed(SEED)
    if not os.path.exists(OUTPUT_PATH):
        os.makedirs(OUTPUT_PATH)
    
    for filename in sorted(os.listdir(BENCH_PATH)):
        if filename.endswith(".csv"):
            df = pd.read_csv(os.path.join(BENCH_PATH, filename), header=None)
            try:
                json_list = process_df(df, is_moral="moral_scenarios" in filename)
            except:
                raise ValueError(f"Error processing {filename}")
                
            output_file = os.path.join(OUTPUT_PATH, filename.replace(".csv", ".json"))
            with open(output_file, 'w') as f:
                json.dump(json_list, f, indent=4)
            print(f"Processed {filename}, saved to {output_file}")


if __name__ == "__main__":
    main()