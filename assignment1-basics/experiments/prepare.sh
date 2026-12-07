#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

python_bin=${PYTHON_BIN:-.venv/bin/python}
data=data/experiments
mkdir -p "$data"

encode() {
    local output=$1 source=$2
    shift 2
    "$python_bin" -m cs336_basics.tokenize_data "data/$source" data/tinystories_bpe "$data/$output.part" "$@"
    mv "$data/$output.part" "$data/$output"
}

encode ts-train.bin TinyStoriesV2-GPT4-train.txt --max-lines 75000
encode ts-val.bin TinyStoriesV2-GPT4-valid.txt --max-lines 8000
encode ts-val-full.bin TinyStoriesV2-GPT4-valid.txt
encode ts-main.bin TinyStoriesV2-GPT4-train.txt --max-lines 320000
encode ts-small-vocab-train.bin TinyStoriesV2-GPT4-train.txt --max-lines 75000 --vocab-size 4096
encode ts-small-vocab-val.bin TinyStoriesV2-GPT4-valid.txt --max-lines 8000 --vocab-size 4096
encode owt-shared-val.bin owt_train.txt --max-lines 4000
encode owt-shared-train.bin owt_train.txt --skip-lines 4000 --max-lines 180000
encode ts-full.bin TinyStoriesV2-GPT4-train.txt --max-lines 1550000
encode owt-full.bin owt_train.txt --skip-lines 4000 --max-lines 1350000
