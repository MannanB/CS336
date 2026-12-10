from typing import Callable, Literal

from transformers import PreTrainedModel, PreTrainedTokenizer
import torch
from cs336_alignment.checkpoint import get_model_and_tokenizer
import torch.nn.functional as F


def tokenize_prompt_and_output(prompt_strs: list[str], output_strs: list[str], 
                               tokenizer: PreTrainedTokenizer, *,
                               output_token_ids: list[list[int]] | None = None) -> dict[str, torch.Tensor]:
    tknzed_prompts = tokenizer(prompt_strs, add_special_tokens=False)["input_ids"]
    tknzed_outputs = output_token_ids
    if tknzed_outputs is None:
        tknzed_outputs = tokenizer(output_strs, add_special_tokens=False)["input_ids"]

    input_ids = []
    labels = []
    response_masks = []

    maxlen = max([len(tknzed_outputs[i])+len(tknzed_prompts[i]) for i in range(len(prompt_strs))])

    for i in range(len(prompt_strs)):
        combined = tknzed_prompts[i]+tknzed_outputs[i]
        x = torch.tensor(combined)
        x = F.pad(x, (0, maxlen - x.shape[-1]), value=tokenizer.pad_token_id)
        input_ids.append(x[:-1])
        labels.append(x[1:])
        # mask should be len(prompt)-1 0s, and len(output) 1s
        mask = [0 for _ in range(len(tknzed_prompts[i])-1)] + [1 for _ in range(len(tknzed_outputs[i]))]
        mask = torch.tensor(mask)
        mask = F.pad(mask, (0, maxlen - 1 - mask.shape[-1]), value=0)
        response_masks.append(mask)

    out = {
        "input_ids": torch.stack(input_ids),
        "labels": torch.stack(labels),
        "response_mask": torch.stack(response_masks),
    }

    return out

def get_response_log_probs(
    model: PreTrainedModel,
    input_ids: torch.Tensor,
    labels: torch.Tensor,
    return_token_entropy: bool = False,
) -> dict[str, torch.Tensor]:
    logits = model(input_ids).logits

    # per token log probs
    log_prob_dtype = torch.float32 if logits.dtype in (torch.bfloat16, torch.float16) else logits.dtype
    log_probs = logits.log_softmax(dim=-1, dtype=log_prob_dtype)

    selected = log_probs.gather(-1, labels.unsqueeze(-1)).squeeze(-1)
    out = {"log_probs": selected}

    if return_token_entropy:
        with torch.no_grad():
            probs = log_probs.exp()
            entropy = -(probs * log_probs).sum(dim=-1)
        out["token_entropy"] = entropy

    return out

def compute_rollout_rewards(
    reward_fn: Callable[[str, str], dict[str, float]],
    rollout_responses: list[str],
    repeated_ground_truths: list[str],
) -> tuple[torch.Tensor, dict[str, float]]:
    rewards = [reward_fn(rollout_responses[i], repeated_ground_truths[i]) for i in range(len(rollout_responses))]

    raw_rewards = [r["reward"] for r in rewards]
    fmt_rewards = [r["format_reward"] for r in rewards]
    ans_rewards = [r["answer_reward"] for r in rewards]

    mean_total = sum(raw_rewards) / len(raw_rewards)
    mean_fmt = sum(fmt_rewards) / len(fmt_rewards)
    mean_ans = sum(ans_rewards) / len(ans_rewards)

    stats = {
        "mean_total": mean_total,
        "mean_fmt": mean_fmt,
        "mean_ans": mean_ans,
        "max_total": max(raw_rewards)
    }

    return torch.tensor(raw_rewards), stats


def compute_group_normalized_rewards(
    raw_rewards: torch.Tensor,
    group_size: int,
    baseline: Literal["mean", "none"] = "mean",
    advantage_eps: float = 1e-6,
    advantage_normalizer: Literal["std", "none", "mean"] = "std",
):
    raw_rewards = raw_rewards.reshape([-1, group_size])

    bsln_num = torch.zeros(raw_rewards.shape[0])
    if baseline == "mean":
        bsln_num = torch.mean(raw_rewards, dim=-1)

    norm = torch.ones(raw_rewards.shape[0])
    if advantage_normalizer == "std":
        norm = torch.std(raw_rewards, dim=-1)
    elif advantage_normalizer == "mean":
        norm = torch.mean(raw_rewards, dim=-1)

    advantages = (raw_rewards - bsln_num[:, None]) / (norm[:, None] + advantage_eps)

    return torch.flatten(advantages), {}

def compute_policy_gradient_loss(
    raw_rewards_or_advantages: torch.Tensor,
    policy_log_probs: torch.Tensor,
    importance_reweighting_method: Literal["none", "noclip", "grpo", "gspo"] = "none",
    old_log_probs: torch.Tensor | None = None,
    cliprange: float | None = None,
    response_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    B = policy_log_probs.shape[0]

    reward_log = -policy_log_probs * raw_rewards_or_advantages.reshape((B, 1)) # (B, S)


    return reward_log, {}

def aggregate_loss_across_microbatch(
    per_token_policy_gradient_loss: torch.Tensor,
    mask: torch.Tensor,
    loss_normalization: Literal["sequence", "constant"] = "sequence",
    normalization_constant: int | None = None,
) -> torch.Tensor:

    if loss_normalization == "constant":
        seq_lens = mask.sum(dim=-1).clamp_min(1) # (B)
        S_level = (per_token_policy_gradient_loss * mask).sum(dim=-1).sum()
        return S_level / normalization_constant

    if loss_normalization == "sequence":
        seq_lens = mask.sum(dim=-1).clamp_min(1) # (B)
        S_level = (per_token_policy_gradient_loss * mask).sum(dim=-1) / seq_lens # (B,)

    final = S_level.sum() / per_token_policy_gradient_loss.shape[0]

    return final
    
def grpo_train_step(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizer,
    optimizer: torch.optim.Optimizer,
    gradient_accumulation_steps: int,
    max_grad_norm: float | None,
    reward_fn: Callable[[str, str], dict[str, float]],
    repeated_prompts: list[str],
    rollout_responses: list[str],
    repeated_ground_truths: list[str],
    group_size: int,
    # Reward normalization
    baseline: Literal["mean", "none"] = "mean",
    advantage_eps: float = 1e-6,
    advantage_normalizer: Literal["std", "none", "mean"] = "std",
    # Importance reweighting and clipping
    importance_reweighting_method: Literal["none", "noclip", "grpo", "gspo"] = "none",
    old_log_probs: torch.Tensor | None = None,
    cliprange: float | None = None,
    # Loss normalization
    loss_normalization: Literal["sequence", "constant"] = "sequence",
    normalization_constant: int | None = None,
    *,
    rollout_token_ids: list[list[int]] | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor | float]]:
    """Run one optimizer step for standard on-policy GRPO."""
    if (baseline, advantage_normalizer, importance_reweighting_method, loss_normalization) != (
        "mean", "std", "none", "sequence"
    ):
        raise NotImplementedError("Only standard on-policy GRPO is supported")

    batch_size = len(rollout_responses)
    if len(repeated_prompts) != batch_size or len(repeated_ground_truths) != batch_size:
        raise ValueError("Prompts, responses, and ground truths must have the same length")
    if not 1 <= gradient_accumulation_steps <= batch_size:
        raise ValueError("Gradient accumulation requires at least one response per microbatch")
    if group_size < 2 or batch_size % group_size:
        raise ValueError("Standard GRPO requires complete groups of at least two responses")

    rewards, reward_stats = compute_rollout_rewards(reward_fn, rollout_responses, repeated_ground_truths)
    advantages, advantage_stats = compute_group_normalized_rewards(
        rewards, group_size, baseline, advantage_eps, advantage_normalizer
    )
    if rollout_token_ids is not None and len(rollout_token_ids) != batch_size:
        raise ValueError("Each rollout must have a corresponding token ID list")
    tokens = tokenize_prompt_and_output(
        repeated_prompts, rollout_responses, tokenizer, output_token_ids=rollout_token_ids
    )
    positions = torch.arange(1, tokens["response_mask"].shape[1] + 1)
    widths = [
        max(1, int((mask * positions).amax()))
        for mask in tokens["response_mask"].tensor_split(gradient_accumulation_steps)
    ]
    needs_backward = [chunk.count_nonzero().item() > 0 for chunk in advantages.tensor_split(gradient_accumulation_steps)]
    # One zero backward preserves Adam's step counter and momentum on all-zero batches.
    if not any(needs_backward):
        needs_backward[0] = True
    device = next(model.parameters()).device
    microbatches = zip(*(
        tensor.to(device).tensor_split(gradient_accumulation_steps)
        for tensor in (tokens["input_ids"], tokens["labels"], tokens["response_mask"], advantages)
    ), strict=True)

    model.train()
    optimizer.zero_grad(set_to_none=True)
    batch_loss = torch.zeros((), device=device)
    entropy_sum = torch.zeros((), device=device)
    loss_stats = {}
    for (input_ids, labels, mask, microbatch_advantages), backward, width in zip(
        microbatches, needs_backward, widths, strict=True
    ):
        input_ids, labels, mask = input_ids[:, :width], labels[:, :width], mask[:, :width]
        with torch.set_grad_enabled(backward):
            scores = get_response_log_probs(model, input_ids, labels, return_token_entropy=True)
        entropy_sum += (scores.pop("token_entropy").detach() * mask).sum()
        if not backward:
            continue
        token_loss, loss_stats = compute_policy_gradient_loss(microbatch_advantages, scores["log_probs"])
        loss = aggregate_loss_across_microbatch(token_loss, mask)
        # Weight by the number of rollouts when microbatches have different sizes.
        scaled_loss = loss * (len(input_ids) / batch_size)
        scaled_loss.backward()
        batch_loss += scaled_loss.detach()

    if max_grad_norm is None:
        grad_norm = torch.nn.utils.get_total_norm([p.grad for p in model.parameters() if p.grad is not None])
    else:
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)

    return batch_loss, {
        **reward_stats,
        **advantage_stats,
        **loss_stats,
        "grad_norm": grad_norm,
        "token_entropy": entropy_sum / tokens["response_mask"].sum().clamp_min(1).item(),
    }


def grpo_experiment(argv: list[str] | None = None) -> None:
    """Run the standard on-policy GSM8K experiments from the command line."""
    import argparse
    import json
    import math
    import os
    import socket
    import sys
    from pathlib import Path
    from random import Random

    parser = argparse.ArgumentParser(description=grpo_experiment.__doc__)
    parser.add_argument("--model", default="allenai/OLMo-2-0425-1B", help="Model ID or local checkpoint directory")
    parser.add_argument("--prompt", default="r1_zero", help="Prompt name or path to a template with {question}")
    parser.add_argument("--train-path", default="data/gsm8k/train.jsonl")
    parser.add_argument("--val-path", default="data/gsm8k/test.jsonl")
    parser.add_argument("--n-train-examples", type=int, default=6400)
    parser.add_argument("--n-val-examples", type=int, default=1024)
    parser.add_argument("--num-rollout-steps", type=int, default=200)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--rollout-batch-size", type=int, default=256, help="Number of responses per rollout")
    parser.add_argument("--train-batch-size", type=int, help="Defaults to --rollout-batch-size for on-policy GRPO")
    parser.add_argument("--group-size", type=int, default=8)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=64)
    parser.add_argument("--sampling-temperature", type=float, default=1.0)
    parser.add_argument("--sampling-top-p", type=float, default=1.0)
    parser.add_argument("--sampling-max-tokens", type=int, default=512)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--eval-every", type=int, default=10)
    parser.add_argument("--log-rollouts-every", type=int, default=40)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--train-gpu", type=int, default=0)
    parser.add_argument("--vllm-gpu", type=int, default=1)
    parser.add_argument("--vllm-port", type=int, default=0, help="0 selects an available loopback port")
    parser.add_argument("--vllm-max-model-len", type=int, default=2048)
    parser.add_argument("--vllm-memory-utilization", type=float, default=0.8)
    parser.add_argument("--vllm-batch-prompts", type=int, default=16)
    parser.add_argument("--vllm-weight-sync", choices=("nccl", "file"), default="nccl")
    parser.add_argument("--wandb-project", default=os.environ.get("WANDB_PROJECT", "cs336-grpo"))
    parser.add_argument("--wandb-group")
    parser.add_argument("--run-name")
    parser.add_argument("--output-dir", type=Path, default=Path("experiments/grpo"))
    args = parser.parse_args(argv)

    args.train_batch_size = args.rollout_batch_size if args.train_batch_size is None else args.train_batch_size
    if args.train_batch_size != args.rollout_batch_size:
        parser.error("Standard on-policy GRPO needs equal rollout and train batch sizes")
    if args.group_size < 2 or args.rollout_batch_size <= 0 or args.rollout_batch_size % args.group_size:
        parser.error("The rollout batch must contain complete groups of at least two responses")
    if not 1 <= args.gradient_accumulation_steps <= args.train_batch_size:
        parser.error("Gradient accumulation requires at least one response per microbatch")
    if min(args.n_train_examples, args.n_val_examples, args.num_rollout_steps, args.eval_every,
           args.log_rollouts_every, args.vllm_batch_prompts, args.sampling_max_tokens) < 1:
        parser.error("Example counts, intervals, rollout steps, and generation limits must be positive")
    if args.train_gpu == args.vllm_gpu or not all(
        0 <= gpu < torch.cuda.device_count() for gpu in (args.train_gpu, args.vllm_gpu)
    ):
        parser.error("Training and vLLM require two distinct visible CUDA GPUs")

    import wandb

    from cs336_alignment.drgrpo_grader import question_only_reward_fn, r1_zero_reward_fn
    from cs336_alignment.eval_prompts import format_prompt, load_gsm8k
    from cs336_alignment.vllm_utils import VLLMServer, start_server

    named_prompts = {
        "question_only": "question_only.prompt",
        "r1_zero": "r1_zero.prompt",
        "r1_zero_three_shot": "r1_zero_three_shot_gsm8k.prompt",
    }
    prompt_dir = Path(__file__).with_name("prompts")
    prompt_path = prompt_dir / named_prompts[args.prompt] if args.prompt in named_prompts else Path(args.prompt)
    template = prompt_path.read_text(encoding="utf-8").replace("{{}}", "{}")
    if "{question}" not in template:
        parser.error("The prompt template must contain {question}")
    tagged_prompt = template.rstrip().endswith("<think>")
    reward_fn = r1_zero_reward_fn if tagged_prompt else question_only_reward_fn

    train_questions, train_answers = load_gsm8k(args.train_path, num=args.n_train_examples)
    val_questions, val_answers = load_gsm8k(args.val_path, num=args.n_val_examples)
    prompts_per_step = args.rollout_batch_size // args.group_size
    if len(train_questions) != args.n_train_examples or len(train_questions) < prompts_per_step:
        parser.error("The training file must contain the requested number of examples and a full rollout batch")
    if len(val_questions) != args.n_val_examples:
        parser.error("The validation file has fewer examples than requested")

    rng = Random(args.seed)
    torch.manual_seed(args.seed)
    device = f"cuda:{args.train_gpu}"
    torch.cuda.set_device(device)
    policy, tokenizer = get_model_and_tokenizer(args.model, device, attn_implementation="sdpa")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    policy.config.use_cache = False
    policy.gradient_checkpointing_enable()
    optimizer = torch.optim.AdamW(policy.parameters(), lr=args.learning_rate, betas=(0.9, 0.95), weight_decay=0.0)

    sampling = {
        "temperature": args.sampling_temperature,
        "top_p": args.sampling_top_p,
        "max_tokens": args.sampling_max_tokens,
        "add_special_tokens": False,
        "stop": ["</answer>"] if tagged_prompt else None,
        "include_stop_str_in_output": tagged_prompt,
    }
    val_prompts = [format_prompt(template, question) for question in val_questions]
    # A bound port check keeps this run from attaching to an unrelated server.
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", args.vllm_port))
        port = listener.getsockname()[1]
    visible_devices = os.environ.get("CUDA_VISIBLE_DEVICES")
    vllm_gpu = visible_devices.split(",")[args.vllm_gpu].strip() if visible_devices else args.vllm_gpu
    server = VLLMServer(args.model, port=port, logging_level="INFO", launch_server=False,
                        weight_sync_backend=args.vllm_weight_sync)

    def evaluate():
        completions = server.generate_completions(val_prompts, {**sampling, "n": 1, "seed": 0},
                                                  batch_size=args.vllm_batch_prompts)
        responses = [completion.text for completion in completions]
        if len(responses) != len(val_answers):
            raise RuntimeError("vLLM returned the wrong number of validation responses")
        _, stats = compute_rollout_rewards(reward_fn, responses, val_answers)
        return {
            "val/total_reward": stats["mean_total"],
            "val/format_reward": stats["mean_fmt"],
            "val/accuracy": stats["mean_ans"],
            "val/mean_response_tokens": sum(len(completion.token_ids) for completion in completions) / len(completions),
        }, responses

    def rollout_table(questions, answers, responses):
        rows = [
            [question, answer, response, reward_fn(response, answer)["reward"]]
            for question, answer, response in zip(questions[:8], answers[:8], responses[:8], strict=True)
        ]
        return wandb.Table(columns=["question", "answer", "response", "reward"], data=rows)

    name = args.run_name or f"{prompt_path.stem}-lr{args.learning_rate:g}-seed{args.seed}"
    group = args.wandb_group or f"{prompt_path.stem}-lr{args.learning_rate:g}"
    config = {**vars(args), "output_dir": str(args.output_dir), "prompt_path": str(prompt_path)}
    with wandb.init(project=args.wandb_project, group=group, name=name, config=config) as run:
        run_dir = args.output_dir / run.id
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "config.json").write_text(
            json.dumps({**config, "name": name, "group": group}, indent=2) + "\n", encoding="utf-8"
        )
        print(f"W&B run {run.id}; local metrics in {run_dir}", flush=True)

        def log(step, metrics, tables=None):
            run.log({**metrics, **(tables or {})}, step=step)
            with (run_dir / "metrics.jsonl").open("a", encoding="utf-8") as output:
                output.write(json.dumps({"step": step, **metrics}) + "\n")
            print(f"step {step}: {metrics}", flush=True)

        try:
            server.process = start_server(
                model_id=args.model,
                host=server.host,
                port=port,
                gpu=vllm_gpu,
                seed=args.seed,
                load_format=server.load_format,
                logging_level=server.logging_level,
                gpu_memory_utilization=args.vllm_memory_utilization,
                max_model_len=args.vllm_max_model_len,
                max_num_seqs=max(args.vllm_batch_prompts,
                                 min(prompts_per_step, args.vllm_batch_prompts) * args.group_size),
                generation_config="vllm",
                executable=str(Path(sys.executable).with_name("vllm")),
                weight_sync_backend=args.vllm_weight_sync,
            )
            server.start()
            server.init_weight_sync(device)
            server.sync_policy_weights(policy)

            val_metrics, val_responses = evaluate()
            log(0, val_metrics, {"val/before": rollout_table(val_questions, val_answers, val_responses)})
            train_order = list(range(len(train_questions)))
            cursor = len(train_order)
            optimizer_has_momentum = False
            for step in range(1, args.num_rollout_steps + 1):
                if cursor + prompts_per_step > len(train_order):
                    rng.shuffle(train_order)
                    cursor = 0
                indices = train_order[cursor : cursor + prompts_per_step]
                cursor += prompts_per_step
                questions = [train_questions[index] for index in indices]
                answers = [train_answers[index] for index in indices]
                prompts = [format_prompt(template, question) for question in questions]
                completions = server.generate_completions(
                    prompts, {**sampling, "n": args.group_size, "seed": args.seed + step},
                    batch_size=args.vllm_batch_prompts,
                )
                if len(completions) != args.rollout_batch_size:
                    raise RuntimeError("vLLM returned the wrong number of training responses")
                responses = [completion.text for completion in completions]
                repeated_prompts = [prompt for prompt in prompts for _ in range(args.group_size)]
                repeated_answers = [answer for answer in answers for _ in range(args.group_size)]
                loss, stats = grpo_train_step(
                    policy, tokenizer, optimizer, args.gradient_accumulation_steps, args.max_grad_norm,
                    reward_fn, repeated_prompts, responses, repeated_answers, args.group_size,
                    rollout_token_ids=[completion.token_ids for completion in completions],
                )
                metrics = {
                    "train/loss": loss.item(),
                    "train/grad_norm": float(stats["grad_norm"]),
                    "train/token_entropy": float(stats["token_entropy"]),
                    "train/total_reward": stats["mean_total"],
                    "train/format_reward": stats["mean_fmt"],
                    "train/answer_reward": stats["mean_ans"],
                }
                if not all(math.isfinite(value) for value in metrics.values()):
                    run.summary["diverged_at_step"] = step
                    log(step, {"train/diverged": 1})
                    return
                tables = {}
                if step % args.log_rollouts_every == 0:
                    repeated_questions = [question for question in questions for _ in range(args.group_size)]
                    tables["train/rollouts"] = rollout_table(repeated_questions, repeated_answers, responses)

                # Until the first nonzero gradient, zero-decay AdamW leaves the initial weights unchanged.
                optimizer_has_momentum = optimizer_has_momentum or metrics["train/grad_norm"] != 0.0
                if optimizer_has_momentum:
                    server.sync_policy_weights(policy)
                last_step = step == args.num_rollout_steps
                if step % args.eval_every == 0 or last_step:
                    val_metrics, val_responses = evaluate()
                    metrics.update(val_metrics)
                    if last_step:
                        tables["val/after"] = rollout_table(val_questions, val_answers, val_responses)
                        run.summary["final_val_reward"] = val_metrics["val/total_reward"]
                        run.summary["final_val_accuracy"] = val_metrics["val/accuracy"]
                log(step, metrics, tables)
        finally:
            server.stop()


if __name__ == "__main__":
    grpo_experiment()



