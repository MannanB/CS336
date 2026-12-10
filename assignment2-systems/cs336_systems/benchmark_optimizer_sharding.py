"""Measure FP32 optimizer sharding with torchrun --standalone --nproc-per-node=2."""

import argparse
import json
import os
from time import perf_counter

import torch
import torch.distributed as dist

from cs336_basics.model import BasicsTransformerLM
from cs336_basics.nn_utils import cross_entropy
from cs336_basics.optimizer import AdamW
from cs336_systems.benchmark_naive_ddp import MODEL_SIZES
from cs336_systems.naive_ddp import NaiveDDP, OptimizerSharder


def tensor_bytes(tensors):
    return sum(tensor.numel() * tensor.element_size() for tensor in tensors)


def memory_sample(model, optimizer, device):
    torch.cuda.synchronize(device)
    return {
        "peak": torch.cuda.max_memory_allocated(device),
        "live": torch.cuda.memory_allocated(device),
        "parameters": tensor_bytes(model.parameters()),
        "gradients": tensor_bytes(p.grad for p in model.parameters() if p.grad is not None),
        "optimizer_state": tensor_bytes(
            value for state in optimizer.state.values() for value in state.values()
            if isinstance(value, torch.Tensor) and value.is_cuda
        ),
    }


def benchmark(device, args):
    d_model, d_ff, layers, heads = MODEL_SIZES[args.model_size]
    torch.cuda.reset_peak_memory_stats(device)
    model = NaiveDDP(BasicsTransformerLM(
        vocab_size=10_000,
        context_length=512,
        d_model=d_model,
        d_ff=d_ff,
        num_layers=layers,
        num_heads=heads,
    ).to(device))
    if args.sharded:
        optimizer = OptimizerSharder(model.parameters(), AdamW, lr=3e-4)
        local_optimizer = optimizer.optim
    else:
        optimizer = local_optimizer = AdamW(model.parameters(), lr=3e-4)
    stages = {"initialized": memory_sample(model, local_optimizer, device)}

    torch.manual_seed(42 + dist.get_rank())
    inputs = torch.randint(10_000, (2, 512), device=device)
    targets = torch.randint(10_000, (2, 512), device=device)
    torch.cuda.synchronize(device)
    timings = []
    # Measure cold memory during the first step, then time warmed-up steps.
    for step in range(1 + args.warmup_iters + args.steps):
        if step == 0:
            torch.cuda.reset_peak_memory_stats(device)
        if step == 1 + args.warmup_iters:
            dist.barrier()
            torch.cuda.synchronize(device)
        start = perf_counter()
        optimizer.zero_grad()
        cross_entropy(model(inputs), targets).backward()
        model.synchronize_gradients_old()
        if step == 0:
            stages["before_step"] = memory_sample(model, local_optimizer, device)
            torch.cuda.reset_peak_memory_stats(device)
        optimizer.step()
        torch.cuda.synchronize(device)
        if step == 0:
            stages["after_step"] = memory_sample(model, local_optimizer, device)
        if step > args.warmup_iters:
            timings.append(perf_counter() - start)

    slowest_timings = torch.tensor(timings, dtype=torch.float64, device=device)
    dist.all_reduce(slowest_timings, op=dist.ReduceOp.MAX)
    measurements = [None] * dist.get_world_size()
    dist.all_gather_object(measurements, stages)
    if dist.get_rank() == 0:
        print(json.dumps({
            "model": args.model_size,
            "sharded": args.sharded,
            "warmup_iters": args.warmup_iters,
            "steps": args.steps,
            "mean_step_ms": slowest_timings.mean().item() * 1000,
            "ranks": measurements,
        }, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-size", choices=MODEL_SIZES, default="xl")
    parser.add_argument("--sharded", action="store_true")
    parser.add_argument("--warmup-iters", type=int, default=5)
    parser.add_argument("--steps", type=int, default=10)
    args = parser.parse_args()
    if os.environ.get("WORLD_SIZE") != "2" or os.environ.get("LOCAL_WORLD_SIZE") != "2":
        parser.error("launch with torchrun --standalone --nproc-per-node=2")
    if args.warmup_iters < 0 or args.steps < 1:
        parser.error("use nonnegative warm-up iterations and positive timed steps")

    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    dist.init_process_group("nccl")
    try:
        benchmark(device, args)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
