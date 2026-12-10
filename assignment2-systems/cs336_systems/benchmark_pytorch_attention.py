import argparse
import csv
from itertools import product
import sys
from time import perf_counter

import torch

from cs336_basics.model import scaled_dot_product_attention


def benchmark(d_model, seq_len, warmup=5, passes=100, attention=scaled_dot_product_attention):
    shape = (8, seq_len, d_model)
    stage = "setup"
    before_backward = None
    forward_total = backward_total = 0.0
    try:
        q, k, v = (
            torch.rand(shape, device="cuda", dtype=torch.float32, requires_grad=True)
            for _ in range(3)
        )
        grad_output = torch.ones_like(q)
        torch.cuda.synchronize()

        for iteration in range(warmup + passes):
            q.grad = k.grad = v.grad = None
            stage = "forward"
            start = perf_counter()
            output = attention(q, k, v)
            torch.cuda.synchronize()
            forward_elapsed = perf_counter() - start

            before_backward = torch.cuda.memory_allocated()
            stage = "backward"
            start = perf_counter()
            output.backward(grad_output)
            torch.cuda.synchronize()
            backward_elapsed = perf_counter() - start
            del output

            if iteration >= warmup:
                forward_total += forward_elapsed
                backward_total += backward_elapsed
    except torch.cuda.OutOfMemoryError:
        return None, None, before_backward if stage == "backward" else None, f"OOM ({stage})"

    return 1000 * forward_total / passes, 1000 * backward_total / passes, before_backward, "OK"


def main():
    parser = argparse.ArgumentParser(description="Benchmark PyTorch attention on CUDA")
    parser.add_argument("--compile", action="store_true", help="Compile attention with TorchInductor")
    args = parser.parse_args()
    torch.manual_seed(42)
    device = torch.cuda.get_device_properties(0)
    print(f"{device.name}: {device.total_memory / 2**30:.2f} GiB", file=sys.stderr)
    writer = csv.writer(sys.stdout)
    writer.writerow(("d_model", "seq_len", "forward_ms", "backward_ms", "before_backward_bytes", "status"))
    for d_model, seq_len in product((16, 32, 64, 128), (256, 1024, 4096, 8192, 16384)):
        attention = scaled_dot_product_attention
        if args.compile:
            torch.compiler.reset()
            attention = torch.compile(attention, fullgraph=True, dynamic=False)
        writer.writerow((d_model, seq_len, *benchmark(d_model, seq_len, attention=attention)))
        sys.stdout.flush()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
