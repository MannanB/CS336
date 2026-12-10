"""Profile XL FSDP weight gathers on two GPUs with torchrun."""

import argparse
import json
import math
import os
from time import perf_counter

import torch
import torch.distributed as dist

from cs336_basics.model import BasicsTransformerLM
from cs336_systems.benchmark_naive_ddp import MODEL_SIZES
from cs336_systems.naive_ddp import FSDP


def instrument_gathers(model, waits):
    names = {layer: name for name, layer in model.module.named_modules()}
    gather = model.gather

    class TimedWork:
        def __init__(self, work, name):
            self.work = work
            self.name = name

        def wait(self):
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            with torch.cuda.nvtx.range(f"Wait for weights: {self.name}"):
                start.record()
                self.work.wait()
                end.record()
            waits.append((self.name, start, end))

    def gather_with_trace(layer, **kwargs):
        keys = [key for key, pending in model.handles.items() if key[0] is layer and pending is None]
        if not keys:
            return gather(layer, **kwargs)
        with torch.cuda.nvtx.range(f"Launch all-gather: {names[layer]}"):
            gather(layer, **kwargs)
        for key in keys:
            work, gathered, shard = model.handles[key]
            model.handles[key] = (TimedWork(work, f"{names[layer]}.{key[1]}"), gathered, shard)

    model.gather = gather_with_trace
    for layer in model.layers:
        def labeled_forward(*args, name=names[layer], forward=layer.forward, **kwargs):
            with torch.cuda.nvtx.range(f"Layer: {name}"):
                return forward(*args, **kwargs)
        layer.forward = labeled_forward


def profile(args, device):
    d_model, d_ff, num_layers, num_heads = MODEL_SIZES["xl"]
    base = BasicsTransformerLM(
        vocab_size=10_000,
        context_length=512,
        d_model=d_model,
        d_ff=d_ff,
        num_layers=num_layers,
        num_heads=num_heads,
    )
    full_fp32_bytes = sum(parameter.numel() * parameter.element_size() for parameter in base.parameters())
    model = FSDP(base.to(device), compute_dtype=torch.bfloat16)
    local_fp32_bytes = sum(parameter.numel() * parameter.element_size() for parameter in model.parameters())
    sharded_full_bytes = sum(math.prod(shape) * 4 for shape in model.shapes.values())
    inputs = torch.randint(10_000, (2, 512), device=device)

    def forward():
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return model(inputs)

    for _ in range(2):
        forward()
    dist.barrier()
    torch.cuda.synchronize(device)
    waits = []
    instrument_gathers(model, waits)
    forward_ms = []
    torch.cuda.reset_peak_memory_stats(device)
    if args.profile:
        torch.cuda.profiler.start()
    for _ in range(2):
        start = perf_counter()
        with torch.cuda.nvtx.range("FSDP XL forward"):
            forward()
            torch.cuda.synchronize(device)
        forward_ms.append((perf_counter() - start) * 1000)
    if args.profile:
        torch.cuda.profiler.stop()

    rank_data = {
        "rank": dist.get_rank(),
        "full_fp32_parameter_bytes": full_fp32_bytes,
        "shardable_fp32_parameter_bytes": sharded_full_bytes,
        "local_fp32_parameter_bytes": local_fp32_bytes,
        "forward_peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
        "forward_ms": forward_ms,
        "gather_waits": [{"parameter": name, "ms": start.elapsed_time(end)} for name, start, end in waits],
    }
    results = [None] * dist.get_world_size()
    dist.all_gather_object(results, rank_data)
    if dist.get_rank() == 0:
        print(json.dumps(results))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", action="store_true")
    args = parser.parse_args()
    if os.environ.get("WORLD_SIZE") != "2" or os.environ.get("LOCAL_WORLD_SIZE") != "2":
        parser.error("launch with torchrun --standalone --nproc-per-node=2")
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    dist.init_process_group("nccl")
    try:
        profile(args, device)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
