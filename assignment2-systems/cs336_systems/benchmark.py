import torch

from cs336_basics.model import BasicsTransformerLM
from cs336_basics.optimizer import AdamW
from cs336_basics.nn_utils import cross_entropy
import torch.cuda.nvtx as nvtx

import argparse, timeit
from contextlib import nullcontext

def benchmark(model, optimizer, data_batch, target, fwd_only, fwd_bwd, fwd_bwd_opt, args):
    
    record_memory = args.device == "cuda" and not args.no_memory_snapshots
    if record_memory:
        torch.cuda.memory._record_memory_history(max_entries=1000000)

    with nvtx.range("fwd"):
        for s in range(args.steps):
            start = timeit.default_timer()
            out = model(data_batch)
            torch.cuda.synchronize() if args.device == "cuda" else None
            end = timeit.default_timer()
            fwd_only.append(end - start)
            
    if record_memory:
        torch.cuda.memory._dump_snapshot(args.memory_snapshot_name+"_fwd.pickle")
        torch.cuda.memory._record_memory_history(enabled=None)

    torch.cuda.reset_peak_memory_stats() if args.device == "cuda" else None

    if record_memory:
        torch.cuda.memory._record_memory_history(max_entries=1000000)
    with nvtx.range("fwd_bwd"):
        for s in range(args.steps):
            optimizer.zero_grad()
            start = timeit.default_timer()
            out = model(data_batch)
            loss = cross_entropy(out, target)
            loss.backward()
            torch.cuda.synchronize() if args.device == "cuda" else None
            end = timeit.default_timer()
            fwd_bwd.append(end - start)

    if record_memory:
        torch.cuda.memory._dump_snapshot(args.memory_snapshot_name+"_fwd_bwd.pickle")
        torch.cuda.memory._record_memory_history(enabled=None)
    torch.cuda.reset_peak_memory_stats() if args.device == "cuda" else None

    if record_memory:
        torch.cuda.memory._record_memory_history(max_entries=1000000)
    with nvtx.range("fwd_bwd_opt"):
        for s in range(args.steps):
            start = timeit.default_timer()
            optimizer.zero_grad()
            out = model(data_batch)
            loss = cross_entropy(out, target)
            loss.backward()
            optimizer.step()
            torch.cuda.synchronize() if args.device == "cuda" else None
            end = timeit.default_timer()
            fwd_bwd_opt.append(end - start)

    if record_memory:
        torch.cuda.memory._dump_snapshot(args.memory_snapshot_name+"_fwd_bwd_opt.pickle")
        torch.cuda.memory._record_memory_history(enabled=None)

    avg_fwd_only = sum(fwd_only) / len(fwd_only)
    avg_fwd_bwd = sum(fwd_bwd) / len(fwd_bwd)
    avg_fwd_bwd_opt = sum(fwd_bwd_opt) / len(fwd_bwd_opt)

    std_fwd_only = (sum((x - avg_fwd_only) ** 2 for x in fwd_only) / len(fwd_only)) ** 0.5
    std_fwd_bwd = (sum((x - avg_fwd_bwd) ** 2 for x in fwd_bwd) / len(fwd_bwd)) ** 0.5
    std_fwd_bwd_opt = (sum((x - avg_fwd_bwd_opt) ** 2 for x in fwd_bwd_opt) / len(fwd_bwd_opt)) ** 0.5

    print(f"Average time for forward pass: {avg_fwd_only:.6f} seconds (std: {std_fwd_only:.6f})")
    print(f"Average time for forward + backward pass: {avg_fwd_bwd:.6f} seconds (std: {std_fwd_bwd:.6f})")
    print(f"Average time for forward + backward + optimizer step: {avg_fwd_bwd_opt:.6f} seconds (std: {std_fwd_bwd_opt:.6f})")
    


def main():
    parser = argparse.ArgumentParser(description="Benchmark a model")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--vocab-size", type=int, required=True)
    parser.add_argument("--mixed-precision", type=bool, default=False)
    parser.add_argument("--context-length", type=int, default=256)
    parser.add_argument("--num-layers", type=int, default=4)
    parser.add_argument("--d-model", type=int, default=256)
    parser.add_argument("--num-heads", type=int, default=4)
    parser.add_argument("--d-ff", type=int, default=1024)
    parser.add_argument("--theta", type=float, default=10000.0)
    parser.add_argument("--norm", choices=("pre", "post", "none"), default="pre")
    parser.add_argument("--ffn", choices=("swiglu", "silu"), default="swiglu")
    parser.add_argument("--no-rope", action="store_true")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--steps", type=int, required=True, help="Total steps, including any completed before resume.")
    parser.add_argument("--warmup-iters", type=int, default=0)
    parser.add_argument("--cosine-cycle-iters", type=int, help="Final cosine iteration. Defaults to --steps.")
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--betas", type=float, nargs=2, default=(0.9, 0.999))
    parser.add_argument("--eps", type=float, default=1e-8)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--memory-snapshot-name", type=str, default="memory_snapshot", help="File name for memory snapshot")
    parser.add_argument("--emit-nvtx", action="store_true", help="Label autograd operations for Nsight Systems")
    parser.add_argument("--compile", action="store_true", help="Compile the Transformer with TorchInductor")
    parser.add_argument("--no-memory-snapshots", action="store_true", help="Time without recording allocator history")
    args = parser.parse_args()
    torch.manual_seed(args.seed)

    model = BasicsTransformerLM(vocab_size=args.vocab_size,
                                context_length=args.context_length,
                                d_model=args.d_model,
                                num_layers=args.num_layers,
                                num_heads=args.num_heads,
                                d_ff=args.d_ff,
                                rope_theta=args.theta).to(args.device)
    optimizer = AdamW(model.parameters(), lr=args.lr, betas=tuple(args.betas), eps=args.eps, weight_decay=args.weight_decay)


    data_batch = torch.randint(0, args.vocab_size, (args.batch_size, args.context_length), device=args.device)
    target = torch.randint(0, args.vocab_size, (args.batch_size, args.context_length), device=args.device)

    fwd_only = []
    fwd_bwd = []
    fwd_bwd_opt = []
    if args.emit_nvtx:
        def enter_block(block, inputs):
            nvtx.range_push(type(block).__name__)

        def exit_block(block, inputs, output):
            nvtx.range_pop()

        for block in model.layers:
            block.register_forward_pre_hook(enter_block)
            block.register_forward_hook(exit_block, always_call=True)

    if args.compile:
        model = torch.compile(model, dynamic=False)

    autograd_labels = torch.autograd.profiler.emit_nvtx(record_shapes=True) if args.emit_nvtx else nullcontext()
    with autograd_labels, torch.amp.autocast(device_type=args.device, dtype=torch.float16, enabled=args.mixed_precision):
        with nvtx.range("warmup"):
            for _ in range(args.warmup_iters):
                if args.compile or args.no_memory_snapshots:
                    optimizer.zero_grad()
                    cross_entropy(model(data_batch), target).backward()
                    optimizer.step()
                else:
                    model(data_batch)
            if args.device == "cuda":
                torch.cuda.synchronize()
        optimizer.zero_grad()
        benchmark(model, optimizer, data_batch, target, fwd_only, fwd_bwd, fwd_bwd_opt, args)



# cmd for 5 warmup steps, 10 benchmark steps, batch size 8, context length 256, d_model 256, num_layers 4, num_heads 4, d_ff 1024, vocab_size 10000:
# python benchmark.py --warmup-iters 5 --steps 10 --batch-size 4 --vocab-size 10000

# Size d_model d_ff num_layers num_heads
# small 768 3072 12 12
# medium 1024 4096 24 16
# large 1280 5120 36 20 (too big)
# xl 2560 10240 32 32 (too big)
# 10B 4608 12288 50 36 (too big)

# cmds for that table
# uv run cs336_systems/benchmark.py --warmup-iters 5 --steps 10 --batch-size 4 --vocab-size 10000 --d-model 768 --d-ff 3072 --num-layers 12 --num-heads 12
# uv run cs336_systems/benchmark.py --warmup-iters 5 --steps 10 --batch-size 4 --vocab-size 10000 --d-model 1024 --d-ff 4096 --num-layers 24 --num-heads 16
# uv run cs336_systems/benchmark.py --warmup-iters 5 --steps 10 --batch-size 4 --vocab-size 10000 --d-model 1280 --d-ff 5120 --num-layers 36 --num-heads 20

# uv run cs336_systems/benchmark.py --warmup-iters 5 --steps 10 --batch-size 4 --vocab-size 10000 --d-model 768 --d-ff 3072 --num-layers 12 --num-heads 12 --mixed-precision True
# uv run cs336_systems/benchmark.py --warmup-iters 5 --steps 10 --batch-size 4 --vocab-size 10000 --d-model 1024 --d-ff 4096 --num-layers 24 --num-heads 16 --mixed-precision True
# uv run cs336_systems/benchmark.py --warmup-iters 5 --steps 10 --batch-size 4 --vocab-size 10000 --d-model 1280 --d-ff 5120 --num-layers 36 --num-heads 20 --mixed-precision True

# all in run_benchmarks.sh

# memory
# cs336_systems/benchmark.py --warmup-iters 5 --steps 1 --batch-size 4 --vocab-size 10000 --d-model 768 --d-ff 3072 --num-layers 12 --num-heads 12 --num-heads 16 --context-length 128 --memory-snapshot-name memory_snapshot_context128 --device cuda
# cs336_systems/benchmark.py --warmup-iters 5 --steps 1 --batch-size 4 --vocab-size 10000 --d-model 768 --d-ff 3072 --num-layers 12 --num-heads 12 --num-heads 16 --context-length 2048 --memory-snapshot-name memory_snapshot_context2048 --device cuda


if __name__ == "__main__":
    main()

