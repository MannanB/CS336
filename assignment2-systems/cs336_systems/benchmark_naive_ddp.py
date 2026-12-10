"""Run with torchrun --standalone --nproc-per-node=2."""

import argparse
from contextlib import nullcontext
import os
from time import perf_counter

import torch
import torch.distributed as dist

from cs336_basics.model import BasicsTransformerLM
from cs336_basics.nn_utils import cross_entropy
from cs336_basics.optimizer import AdamW
from cs336_systems.naive_ddp import DDP, NaiveDDP

MODEL_SIZES = {
    "medium": (1024, 4096, 24, 16),
    "large": (1280, 5120, 36, 20),
    "xl": (2560, 10240, 32, 32),
}


def benchmark(device, args):
    d_model, d_ff, num_layers, num_heads = MODEL_SIZES[args.model_size]
    wrapper = DDP if args.gradient_reduction == "overlap" else NaiveDDP
    model = wrapper(BasicsTransformerLM(
        vocab_size=args.vocab_size,
        context_length=args.context_length,
        d_model=d_model,
        d_ff=d_ff,
        num_layers=num_layers,
        num_heads=num_heads,
    ).to(device))
    optimizer = AdamW(model.parameters(), lr=3e-4)
    if args.gradient_reduction == "overlap":
        synchronize_gradients = model.finish_gradient_synchronization
    elif args.gradient_reduction == "flat":
        synchronize_gradients = model.synchronize_gradients
    else:
        synchronize_gradients = model.synchronize_gradients_old
        
    torch.manual_seed(42 + dist.get_rank())
    shape = (args.batch_size_per_gpu, args.context_length)
    inputs = torch.randint(args.vocab_size, shape, device=device)
    targets = torch.randint(args.vocab_size, shape, device=device)
    torch.cuda.synchronize(device)

    timings = []
    for step in range(args.warmup_iters + args.steps):
        if step == args.warmup_iters:
            dist.barrier()
            torch.cuda.synchronize(device)
            if args.profile:
                torch.cuda.profiler.start()

        start = perf_counter()
        optimizer.zero_grad()
        loss = cross_entropy(model(inputs), targets)
        with torch.cuda.nvtx.range("Backward") if args.profile else nullcontext():
            loss.backward()
        torch.cuda.synchronize(device)

        communication_start = perf_counter()
        with torch.cuda.nvtx.range("Finish gradient synchronization") if args.profile else nullcontext():
            synchronize_gradients()
        torch.cuda.synchronize(device)
        communication_time = perf_counter() - communication_start

        optimizer.step()
        torch.cuda.synchronize(device)
        if step >= args.warmup_iters:
            timings.append((perf_counter() - start, communication_time))

    if args.profile:
        torch.cuda.profiler.stop()

    local_timings = torch.tensor(timings, dtype=torch.float64, device=device)
    per_rank = [torch.empty_like(local_timings) for _ in range(dist.get_world_size())]
    dist.all_gather(per_rank, local_timings)
    if dist.get_rank() == 0:
        times = torch.stack(per_rank).cpu()
        # Pair each step's wall time with communication time from the same rank.
        slowest_ranks = times[:, :, 0].argmax(dim=0)
        step_times, communication_times = times[slowest_ranks, torch.arange(args.steps)].unbind(dim=1)
        communication_fraction = communication_times.sum() / step_times.sum()
        devices = ", ".join(torch.cuda.get_device_name(index) for index in range(2))
        print(f"{args.model_size.upper()} FP32, 1 node x 2 GPUs ({devices}), NCCL")
        print(f"Batch/GPU: {args.batch_size_per_gpu}; context: {args.context_length}; vocab: {args.vocab_size}")
        print(f"Warm-up steps: {args.warmup_iters}; timed steps: {args.steps}")
        print(f"Mean training step: {step_times.mean() * 1000:.3f} ms")
        print(f"Mean gradient synchronization: {communication_times.mean() * 1000:.3f} ms")
        print(f"Fraction spent synchronizing gradients: {communication_fraction:.2%}")


def main():
    parser = argparse.ArgumentParser(description="Benchmark naïve DDP with the XL Transformer")
    parser.add_argument("--model-size", choices=MODEL_SIZES, default="xl")
    parser.add_argument("--gradient-reduction", choices=("individual", "flat", "overlap"), default="individual")
    parser.add_argument("--profile", action="store_true", help="Bracket timed steps for Nsight Systems")
    parser.add_argument("--batch-size-per-gpu", type=int, default=2)
    parser.add_argument("--context-length", type=int, default=512)
    parser.add_argument("--vocab-size", type=int, default=10000)
    parser.add_argument("--warmup-iters", type=int, default=5)
    parser.add_argument("--steps", type=int, default=10)
    args = parser.parse_args()

    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    dist.init_process_group("nccl")
    try:
        benchmark(device, args)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
