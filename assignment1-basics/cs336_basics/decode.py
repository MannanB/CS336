import argparse
import json
import sys
from pathlib import Path

import torch

from cs336_basics.bpe import Tokenizer
from cs336_basics.transformers import TransformerLM, generate


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate text with a trained Transformer LM.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True, help="JSON saved alongside training metrics.")
    parser.add_argument("--tokenizer-dir", type=Path, required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    config = json.loads(args.config.read_text())
    keys = ("vocab_size", "context_length", "num_layers", "theta", "d_model", "num_heads")
    d_ff = config["d_ff"]
    if d_ff is None:
        d_ff = 64 * max(1, round(config["d_model"] / 24))
    model = TransformerLM(
        **{key: config[key] for key in keys},
        d_ff=d_ff, device=args.device, norm=config["norm"], ffn=config["ffn"], use_rope=not config["no_rope"],
    )
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    tokenizer = Tokenizer.from_files(
        args.tokenizer_dir / "vocab.json", args.tokenizer_dir / "merges.json", ["<|endoftext|>"]
    )
    eos = tokenizer.token_ids[b"<|endoftext|>"]
    prompt = torch.tensor(tokenizer.encode(args.prompt), device=args.device, dtype=torch.long)
    torch.manual_seed(args.seed)
    completion = generate(model, prompt, eos, args.max_new_tokens, args.temperature, args.top_p).tolist()
    print(args.prompt + tokenizer.decode(completion))
    print(f"generated_tokens={len(completion)} stopped_at_eos={bool(completion and completion[-1] == eos)}",
          file=sys.stderr)


if __name__ == "__main__":
    main()
