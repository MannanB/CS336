import argparse
from itertools import islice
from pathlib import Path

import numpy as np

from cs336_basics.bpe import Tokenizer


def main() -> None:
    parser = argparse.ArgumentParser(description="Encode text into raw uint16 token IDs.")
    parser.add_argument("source", type=Path)
    parser.add_argument("tokenizer_dir", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--skip-lines", type=int, default=0)
    parser.add_argument("--max-lines", type=int)
    parser.add_argument("--vocab-size", type=int, help="Keep a prefix of this tokenizer's learned merges.")
    args = parser.parse_args()
    tokenizer = Tokenizer.from_files(
        args.tokenizer_dir / "vocab.json", args.tokenizer_dir / "merges.json", ["<|endoftext|>"]
    )
    if args.vocab_size is not None:
        vocab = {index: token for index, token in tokenizer.vocab.items() if index < args.vocab_size}
        if not 257 <= args.vocab_size <= len(tokenizer.vocab):
            parser.error("--vocab-size must retain the byte tokens and be within the tokenizer vocabulary")
        token_bytes = set(vocab.values())
        merges = [pair for pair in tokenizer.merge_ranks if b"".join(pair) in token_bytes]
        tokenizer = Tokenizer(vocab, merges, tokenizer.special_tokens)
    if max(tokenizer.vocab) > np.iinfo(np.uint16).max:
        parser.error("vocabulary does not fit uint16")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    stop = None if args.max_lines is None else args.skip_lines + args.max_lines
    token_count = 0
    with args.source.open(encoding="utf-8") as source, args.output.open("wb") as output:
        for line in islice(source, args.skip_lines, stop):
            tokens = np.asarray(tokenizer.encode(line), dtype=np.uint16)
            tokens.tofile(output)
            token_count += tokens.size
    print(f"{args.output}: {token_count} tokens")


if __name__ == "__main__":
    main()
