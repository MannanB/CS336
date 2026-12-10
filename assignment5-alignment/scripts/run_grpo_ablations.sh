#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."

stage=${1:-all}
if (($#)); then
    shift
fi
case "$stage" in
    smoke|baseline|lr|prompts|all) ;;
    *)
        printf 'Usage: %s {smoke|baseline|lr|prompts|all} [shared GRPO CLI options]\n' "$0" >&2
        exit 2
        ;;
esac

python_bin=${PYTHON_BIN:-.venv/bin/python}
base_lr=${BASE_LR:-1e-5}
sweep_low=${SWEEP_LOW_LR:-3e-6}
sweep_high=${SWEEP_HIGH_LR:-3e-5}
smoke_steps=${SMOKE_STEPS:-50}
ablation_steps=${ABLATION_STEPS:-200}
read -r -a baseline_seeds <<< "${BASELINE_SEEDS:-0 1 2 3}"
read -r -a lr_seeds <<< "${LR_SEEDS:-0 1}"
read -r -a prompt_seeds <<< "${PROMPT_SEEDS:-0 1 2}"
common_args=("$@")

run() {
    local prompt=$1 lr=$2 seed=$3 steps=$4 group=$5
    "$python_bin" -u -m cs336_alignment.grpo_train "${common_args[@]}" \
        --prompt "$prompt" --learning-rate "$lr" --seed "$seed" \
        --num-rollout-steps "$steps" --wandb-group "$group" --run-name "$group-seed$seed"
}

if [[ "$stage" == smoke || "$stage" == all ]]; then
    run r1_zero "$base_lr" 0 "$smoke_steps" smoke
fi

if [[ "$stage" == baseline || "$stage" == all ]]; then
    for seed in "${baseline_seeds[@]}"; do
        run r1_zero "$base_lr" "$seed" "$ablation_steps" "r1_zero-lr$base_lr"
    done
fi

if [[ "$stage" == lr || "$stage" == all ]]; then
    # Reuse the baseline group's results for the middle learning rate.
    for lr in "$sweep_low" "$sweep_high"; do
        for seed in "${lr_seeds[@]}"; do
            run r1_zero "$lr" "$seed" "$ablation_steps" "r1_zero-lr$lr"
        done
    done
fi

if [[ "$stage" == prompts || "$stage" == all ]]; then
    for prompt in question_only r1_zero_three_shot; do
        for seed in "${prompt_seeds[@]}"; do
            run "$prompt" "$base_lr" "$seed" "$ablation_steps" "$prompt-lr$base_lr"
        done
    done
fi
