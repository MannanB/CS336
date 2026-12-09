#!/usr/bin/env bash
set -euo pipefail

project_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)

exec "$project_dir/remote.sh" assignment2-systems bash -c '
failed=0
for precision in fp32 mixed; do
    for config in "768 3072 12 12" "1024 4096 24 16"; do
        read -r d_model d_ff layers heads <<< "$config"

        extra_args=()
        if [[ "$precision" == mixed ]]; then
            extra_args=(--mixed-precision True)
        fi

        printf "\n=== %s | d-model=%s | layers=%s ===\n" \
            "$precision" "$d_model" "$layers"

        uv run python cs336_systems/benchmark.py \
            --device cuda --warmup-iters 5 --steps 10 \
            --batch-size 4 --vocab-size 10000 \
            --d-model "$d_model" --d-ff "$d_ff" \
            --num-layers "$layers" --num-heads "$heads" \
            "${extra_args[@]}" || {
                printf "Benchmark failed (exit %s)\n" "$?" >&2
                failed=1
            }
    done
done
exit "$failed"
'
