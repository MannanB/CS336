import argparse
import csv
import json
import math
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter

import numpy as np
import torch

from cs336_basics.transformers import (
    AdamW,
    TransformerLM,
    crossEntropy,
    get_batch,
    get_lr_cosine_schedule,
    gradient_clipping,
    load_checkpoint,
    save_checkpoint,
)


def open_tokens(path: Path, dtype: str, context_length: int) -> np.ndarray:
    if path.suffix == ".npy":
        tokens = np.load(path, mmap_mode="r", allow_pickle=False)
    else:
        tokens = np.memmap(path, mode="r", dtype=dtype)
    if tokens.ndim != 1 or not np.issubdtype(tokens.dtype, np.integer) or len(tokens) <= context_length:
        raise ValueError(f"{path} must contain a 1D integer array longer than the context length")
    return tokens


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a Transformer LM on memory-mapped token IDs.")
    parser.add_argument("--train-data", type=Path, required=True)
    parser.add_argument("--val-data", type=Path, required=True)
    parser.add_argument("--data-dtype", default="uint16", help="Token dtype for raw files. .npy stores its own dtype.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--checkpoint-every", type=int, default=100)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--metrics", type=Path, help="CSV of validation and training losses, steps, and elapsed seconds.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-batches", type=int, default=4)
    parser.add_argument("--eval-batch-size", type=int, default=8)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--vocab-size", type=int, required=True)
    parser.add_argument("--context-length", type=int, default=256)
    parser.add_argument("--num-layers", type=int, default=4)
    parser.add_argument("--d-model", type=int, default=256)
    parser.add_argument("--num-heads", type=int, default=4)
    parser.add_argument("--d-ff", type=int)
    parser.add_argument("--theta", type=float, default=10000.0)
    parser.add_argument("--norm", choices=("pre", "post", "none"), default="pre")
    parser.add_argument("--ffn", choices=("swiglu", "silu"), default="swiglu")
    parser.add_argument("--no-rope", action="store_true")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--steps", type=int, required=True, help="Total steps, including any completed before resume.")
    parser.add_argument("--warmup-iters", type=int, default=0)
    parser.add_argument("--cosine-cycle-iters", type=int, help="Final cosine iteration. Defaults to --steps.")
    parser.add_argument("--max-lr", type=float, default=3e-4)
    parser.add_argument("--min-lr", type=float, default=3e-5)
    parser.add_argument("--betas", type=float, nargs=2, default=(0.9, 0.999))
    parser.add_argument("--eps", type=float, default=1e-8)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    args = parser.parse_args()

    if min(args.steps, args.batch_size, args.context_length, args.log_every, args.val_batches,
           args.checkpoint_every, args.num_heads, args.d_model, args.num_layers, args.vocab_size,
           args.eval_batch_size) < 1:
        parser.error("sizes and intervals must be positive")
    if args.d_model % (2 * args.num_heads):
        parser.error("--d-model must be divisible by twice --num-heads for RoPE")
    cosine_end = args.steps if args.cosine_cycle_iters is None else args.cosine_cycle_iters
    if not 0 <= args.warmup_iters <= cosine_end:
        parser.error("warmup must be between zero and the final cosine iteration")

    train_tokens = open_tokens(args.train_data, args.data_dtype, args.context_length)
    val_tokens = open_tokens(args.val_data, args.data_dtype, args.context_length)
    torch.manual_seed(args.seed)
    d_ff = args.d_ff if args.d_ff is not None else 64 * max(1, round(args.d_model / 24))
    model = TransformerLM(
        vocab_size=args.vocab_size, context_length=args.context_length, num_layers=args.num_layers,
        theta=args.theta, d_model=args.d_model, num_heads=args.num_heads, d_ff=d_ff, device=args.device,
        norm=args.norm, ffn=args.ffn, use_rope=not args.no_rope,
    )
    optimizer = AdamW(
        model.parameters(), lr=args.max_lr, betas=tuple(args.betas), eps=args.eps, weight_decay=args.weight_decay,
    )
    completed = load_checkpoint(args.resume, model, optimizer) if args.resume else 0
    if completed >= args.steps:
        print(f"Checkpoint already has {completed} completed steps.")
        return
    args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
    elapsed_offset = 0.0
    if args.metrics:
        args.metrics.parent.mkdir(parents=True, exist_ok=True)
        if args.resume and args.metrics.exists():
            with args.metrics.open(newline="") as file:
                rows = [row for row in csv.DictReader(file) if int(row["step"]) <= completed]
            elapsed_offset = float(rows[-1]["seconds"]) if rows else 0.0
        else:
            rows = []
        with args.metrics.open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=("step", "tokens", "seconds", "lr", "train_loss", "val_loss"))
            writer.writeheader()
            writer.writerows(rows)
        args.metrics.with_suffix(".json").write_text(json.dumps(vars(args), default=str, indent=2) + "\n")
    started = perf_counter()

    for iteration in range(completed, args.steps):
        lr = get_lr_cosine_schedule(iteration, args.max_lr, args.min_lr, args.warmup_iters, cosine_end)
        for group in optimizer.param_groups:
            group["lr"] = lr
        optimizer.zero_grad(set_to_none=True)
        rng = np.random.default_rng([args.seed, iteration])
        inputs, targets = get_batch(train_tokens, args.batch_size, args.context_length, args.device, rng=rng)
        loss = crossEntropy(model(inputs), targets)
        loss.backward()
        gradient_clipping(model.parameters(), args.max_grad_norm)
        optimizer.step()

        step = iteration + 1
        if step == 1 or step % args.log_every == 0 or step == args.steps:
            model.eval()
            val_rng = np.random.default_rng(args.seed + 1)
            with torch.no_grad():
                val_loss = 0.0
                for _ in range(args.val_batches):
                    inputs, targets = get_batch(val_tokens, args.eval_batch_size, args.context_length,
                                                args.device, rng=val_rng)
                    val_loss += crossEntropy(model(inputs), targets).item()
            model.train()
            train_loss = loss.item()
            val_loss /= args.val_batches
            elapsed = elapsed_offset + perf_counter() - started
            print(f"step={step} seconds={elapsed:.1f} lr={lr:.6g} train_loss={train_loss:.4f} "
                  f"val_loss={val_loss:.4f}", flush=True)
            if args.metrics:
                with args.metrics.open("a", newline="") as file:
                    csv.writer(file).writerow((step, step * args.batch_size * args.context_length,
                                               elapsed, lr, train_loss, val_loss))
            if not math.isfinite(train_loss) or not math.isfinite(val_loss):
                raise FloatingPointError(f"Non-finite loss at step {step}")

        if step % args.checkpoint_every == 0 or step == args.steps:
            with NamedTemporaryFile(dir=args.checkpoint.parent, delete=False) as file:
                temporary_path = Path(file.name)
            try:
                save_checkpoint(model, optimizer, step, temporary_path)
                temporary_path.replace(args.checkpoint)
            finally:
                temporary_path.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
