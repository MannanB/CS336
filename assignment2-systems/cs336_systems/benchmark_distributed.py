import argparse
import os
from time import perf_counter

import torch
import torch.distributed as dist
import torch.multiprocessing as mp


def distributed_all_reduce(rank, world_size, sizes_mb, warmup, steps):
    os.environ.setdefault("MASTER_ADDR", "localhost")
    os.environ.setdefault("MASTER_PORT", "29500")
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", rank=rank, world_size=world_size)
    try:
        for size_mb in sizes_mb:
            data = torch.zeros(size_mb * 1_000_000 // 4, device=rank, dtype=torch.float32)
            for _ in range(warmup):
                dist.all_reduce(data)
            elapsed = []
            for _ in range(steps):
                dist.barrier()
                torch.cuda.synchronize()
                start = perf_counter()
                dist.all_reduce(data)
                torch.cuda.synchronize()
                elapsed.append(perf_counter() - start)
            durations = torch.tensor(elapsed, device=data.device)
            dist.all_reduce(durations, op=dist.ReduceOp.MAX)
            if rank == 0:
                print(f"{world_size},{size_mb},{durations.mean().item() * 1000:.6f}", flush=True)
    finally:
        dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser(description="Benchmark single-node NCCL all-reduce")
    parser.add_argument("--world-size", type=int, nargs="+", default=[1, 2])
    parser.add_argument("--vector-mb", type=int, nargs="+", default=[1, 10, 100, 1000])
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--steps", type=int, default=20)
    args = parser.parse_args()
    print("gpus,data_mb,mean_ms", flush=True)
    for world_size in args.world_size:
        mp.spawn(
            distributed_all_reduce,
            args=(world_size, args.vector_mb, args.warmup, args.steps),
            nprocs=world_size,
            join=True,
        )


if __name__ == "__main__":
    main()
