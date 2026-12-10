import json

from cs336_alignment.drgrpo_grader import question_only_reward_fn, r1_zero_reward_fn
from cs336_alignment.vllm_utils import generate_completions

def run_prompts(
    prompts: list[str],
    *,
    stop: str | None = None,
    vllm_base_url: str = "http://127.0.0.1:8000",
) -> list[str]:
    completions = generate_completions(
        vllm_base_url=vllm_base_url,
        model_id="allenai/OLMo-2-0425-1B",
        prompts=prompts,
        sampling_params={
            "temperature": 1.0,
            "max_tokens": 512,
            "n": 1,
            "seed": 0,
            "stop": [stop] if stop is not None else None,
            "include_stop_str_in_output": True,
        },
        batch_size=64,
    )
    return [completion.text for completion in completions]

def load_prompt(path):
    with open(path, "r") as f:
        a = f.read()
    return a

def format_prompt(prompt, question):
    return prompt.replace("{question}", question)

def load_gsm8k(path, num=-1):
    questions = []
    answers = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip(): continue
            if len(questions) == num:
                break
            d = json.loads(line)
            questions.append(d["question"])
            answers.append(d["answer"].split("####")[-1].strip())
    return questions, answers

def test_prompt(questions, answers, prompt, grader, name, *, stop=None):
    formatted = [format_prompt(prompt, question) for question in questions]

    generated_answers = run_prompts(formatted, stop=stop)

    with open(name+".txt", "w") as f:
        f.write("\n\n\n".join(generated_answers))

    num_both = 0
    num_format = 0
    num_correct = 0
    num_none = 0
    for i in range(len(answers)):
        grade = grader(generated_answers[i], answers[i])
        if grade["format_reward"] and grade["answer_reward"]:
            num_both += 1
        elif grade["format_reward"]:
            num_format += 1
        elif grade["answer_reward"]:
            num_correct += 1
        else:
            num_none += 1

    print(f"Total questions: {str(len(generated_answers))}")
    print(f"# both: {num_both} ({round(num_both / len(answers) * 100, 2)})")
    print(f"# format only: {num_format} ({round(num_format / len(answers) * 100, 2)})")
    print(f"# correct only: {num_correct} ({round(num_correct / len(answers) * 100, 2)})")
    print(f"# none: {num_none} ({round(num_none / len(answers) * 100, 2)})")

def main():
    questions, answers = load_gsm8k("./data/gsm8k/test.jsonl")

    q_only_prompt = load_prompt("./cs336_alignment/prompts/question_only.prompt")
    r1_zero_prompt = load_prompt("./cs336_alignment/prompts/r1_zero.prompt")
    r1_zero_3_prompt = load_prompt("./cs336_alignment/prompts/r1_zero_three_shot_gsm8k.prompt")

    print("=== QUESTION ONLY ===")
    test_prompt(questions, answers, q_only_prompt, question_only_reward_fn, "question_only")
    print("\n=== R1 ZERO ===")
    test_prompt(questions, answers, r1_zero_prompt, r1_zero_reward_fn, "r1_zero", stop="</answer>")
    print("\n=== R1 ZERO THREE SHOT ===")
    test_prompt(questions, answers, r1_zero_3_prompt, r1_zero_reward_fn, "r1_zero_3", stop="</answer>")

"""
=== QUESTION ONLY ===
Total questions: 1319
# both: 1 (0.08)
# format only: 324 (24.56)
# correct only: 0 (0.0)
# none: 994 (75.36)

=== R1 ZERO ===
Total questions: 1319
# both: 1 (0.08)
# format only: 818 (62.02)
# correct only: 0 (0.0)
# none: 500 (37.91)

=== R1 ZERO THREE SHOT ===
Total questions: 1319
# both: 257 (19.48)
# format only: 999 (75.74)
# correct only: 0 (0.0)
# none: 63 (4.78)
# """


if __name__ == "__main__":
    main()
