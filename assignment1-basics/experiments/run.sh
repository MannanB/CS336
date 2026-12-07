#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

python_bin=${PYTHON_BIN:-.venv/bin/python}
device=${DEVICE:-mps}
checkpoint_dir=data/experiments/checkpoints
mkdir -p "$checkpoint_dir"

run() {
    local name=$1 corpus=$2 steps=$3 batch=$4 lr=$5
    shift 5
    local train=ts-train val=ts-val
    case "$corpus" in
        ts-main) train=ts-main ;;
        ts-full) train=ts-full; val=ts-val-full ;;
        ts-small-vocab) train=ts-small-vocab-train; val=ts-small-vocab-val ;;
        owt) train=owt-shared-train; val=owt-shared-val ;;
        owt-full) train=owt-full; val=owt-shared-val ;;
    esac
    "$python_bin" -m cs336_basics.train --device "$device" \
        --train-data "data/experiments/$train.bin" --val-data "data/experiments/$val.bin" \
        --vocab-size 10000 --context-length 256 --d-model 512 --d-ff 1344 \
        --num-heads 16 --num-layers 4 --steps "$steps" --batch-size "$batch" \
        --max-lr "$lr" --min-lr "$("$python_bin" -c 'import sys; print(float(sys.argv[1]) / 10)' "$lr")" \
        --warmup-iters "$((steps / 20))" --log-every "$((steps / 10 > 0 ? steps / 10 : 1))" \
        --val-batches 2 --checkpoint-every 500 --checkpoint "$checkpoint_dir/$name.pt" \
        --metrics "experiments/$name.csv" "$@" > "experiments/$name.log" 2>&1
}

decode_corpus() {
    local corpus=$1 suffix=$2 prompt=$3
    "$python_bin" -m cs336_basics.decode --device "$device" --temperature 0.8 --top-p 0.9 \
        --checkpoint "$checkpoint_dir/$corpus$suffix.pt" --config "experiments/$corpus$suffix.json" \
        --tokenizer-dir data/tinystories_bpe --prompt "$prompt" > "experiments/$corpus$suffix-generated.txt" \
        2> "experiments/$corpus$suffix-generated.log"
}

case "${1:-}" in
    sweep)
        for lr in 0.0003 0.001 0.003 0.01 0.03 0.1 1.0; do
            run "lr-$lr" ts 80 8 "$lr" || {
                if ! grep -q 'Non-finite loss' "experiments/lr-$lr.log"; then
                    cat "experiments/lr-$lr.log" >&2
                    exit 1
                fi
            }
        done
        ;;
    batches)
        lr=${2:?provide a peak LR}
        for batch in 1 8 32 64 128 256 512; do
            steps=$((512 / batch))
            run "batch-$batch" ts "$steps" "$batch" "$lr" --eval-batch-size 8 || {
                if ! grep -qi 'out of memory' "experiments/batch-$batch.log"; then
                    cat "experiments/batch-$batch.log" >&2
                    exit 1
                fi
                break
            }
        done
        ;;
    ablations)
        lr=${2:?provide a peak LR}
        run ablation-base ts 100 8 "$lr"
        run no-norm ts 100 8 "$lr" --norm none
        run no-norm-low ts 100 8 0.0003 --norm none
        run post-norm ts 100 8 "$lr" --norm post
        run nope ts 100 8 "$lr" --no-rope
        run silu ts 100 8 "$lr" --ffn silu
        ;;
    settings)
        lr=${2:?provide a peak LR}
        run context-128 ts 80 8 "$lr" --context-length 128
        run vocab-4096 ts-small-vocab 80 8 "$lr" --vocab-size 4096
        run optimizer-alt ts 80 8 "$lr" --warmup-iters 10 --betas 0.9 0.95 --eps 1e-7 --weight-decay 0.1
        ;;
    main)
        lr=${2:?provide a peak LR}
        for batch in 48 56 128; do
            steps=$((512 / batch))
            if ! PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.85 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.70 \
                run "batch-$batch" ts "$steps" "$batch" "$lr"; then
                if ! grep -qi 'out of memory' "experiments/batch-$batch.log"; then
                    cat "experiments/batch-$batch.log" >&2
                    exit 1
                fi
            fi
        done
        "$python_bin" experiments/update_writeup.py
        run tinystories ts-full "${3:-5000}" 32 "$lr" --val-batches 8 --eval-batch-size 16
        decode_corpus tinystories "" 'Once upon a time'
        "$python_bin" experiments/update_writeup.py
        run openwebtext owt-full "${3:-5000}" 32 "$lr" --val-batches 8 --eval-batch-size 16
        decode_corpus openwebtext "" 'The history of science'
        "$python_bin" experiments/update_writeup.py
        ;;
    pilot)
        lr=${2:?provide a peak LR}
        run tinystories-pilot ts-main 200 16 "$lr" --val-batches 4
        run openwebtext-pilot owt 200 16 "$lr" --val-batches 4
        decode_corpus tinystories -pilot 'Once upon a time'
        decode_corpus openwebtext -pilot 'The history of science'
        "$python_bin" experiments/update_writeup.py
        ;;
    *) echo "Usage: bash experiments/run.sh {sweep|batches|ablations|settings|pilot|main} [peak_lr] [main_steps]" >&2; exit 2 ;;
esac
