"""Benchmark causal attention on one GPU and write the latency table as CSV."""

import argparse
import csv
from inspect import signature
from itertools import product
import sys

import torch
from triton.testing import do_bench

from cs336_basics.model import scaled_dot_product_attention
from cs336_systems.triton_fa import CausalSelfAttention


def measure(phase):
    try:
        return round(phase(), 6)
    except torch.cuda.OutOfMemoryError:
        return "OOM"
    except RuntimeError as error:
        if "NVML_SUCCESS == r" in str(error) and "CUDACachingAllocator" in str(error):
            return "NVML error"
        raise
    finally:
        torch.cuda.empty_cache()


def benchmark_attention(attention, inputs, grad_output):
    def forward():
        return attention(*inputs)

    def backward():
        # Build the graph outside the timer and reuse it without accumulating grads.
        output = forward()
        return do_bench(
            lambda: torch.autograd.grad(output, inputs, grad_output, retain_graph=True),
            return_mode="median",
        )

    def forward_backward():
        torch.autograd.grad(forward(), inputs, grad_output)

    return (
        measure(lambda: do_bench(forward, return_mode="median")),
        measure(backward),
        measure(lambda: do_bench(forward_backward, return_mode="median")),
    )


def benchmark_pytorch(inputs, grad_output):
    try:
        positions = torch.arange(inputs[0].shape[-2], device=inputs[0].device)
        mask = positions[:, None] >= positions[None, :]
    except torch.cuda.OutOfMemoryError:
        return ("OOM",) * 3
    return benchmark_attention(
        lambda q, k, v: scaled_dot_product_attention(q, k, v, mask=mask),
        inputs,
        grad_output,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--min-seq-len", type=int, default=128)
    args = parser.parse_args()
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    torch.manual_seed(42)

    # The current wrapper's fourth argument selects the backend, not causality.
    # Only benchmark Triton once its fourth argument is a real causal flag.
    triton_supports_causal = list(signature(CausalSelfAttention.forward).parameters)[4:5] == ["is_causal"]
    if not triton_supports_causal:
        print("Triton skipped: CausalSelfAttention needs an is_causal argument.", file=sys.stderr)

    writer = csv.writer(sys.stdout)
    writer.writerow((
        "seq_len", "head_dim", "dtype",
        "pytorch_forward_ms", "pytorch_backward_ms", "pytorch_forward_backward_ms",
        "triton_forward_ms", "triton_backward_ms", "triton_forward_backward_ms",
    ))
    for seq_len, head_dim, dtype in product(
        (2**power for power in range(7, 17) if 2**power >= args.min_seq_len),
        (16, 32, 64, 128),
        (torch.bfloat16, torch.float32),
    ):
        shape = (1, seq_len, head_dim)
        inputs = tuple(
            torch.randn(shape, dtype=dtype, device=device, requires_grad=True)
            for _ in range(3)
        )
        grad_output = torch.randn(shape, dtype=dtype, device=device)
        torch.cuda.synchronize(device)

        pytorch_times = benchmark_pytorch(inputs, grad_output)
        torch.cuda.empty_cache()
        if triton_supports_causal:
            triton_times = benchmark_attention(
                lambda q, k, v: CausalSelfAttention.apply(q, k, v, True),
                inputs,
                grad_output,
            )
        else:
            triton_times = ("unavailable",) * 3

        writer.writerow((seq_len, head_dim, str(dtype), *pytorch_times, *triton_times))
        sys.stdout.flush()


if __name__ == "__main__":
    main()
