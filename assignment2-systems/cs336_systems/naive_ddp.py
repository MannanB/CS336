from typing import Any, Type

import torch
import torch.nn as nn
import torch.distributed as dist
import os

from cs336_basics.data import get_batch
from cs336_basics.model import Embedding, Linear
from torch.utils.checkpoint import checkpoint


class NaiveDDP(torch.nn.Module):
    def __init__(self, module):
        super().__init__()
        self.module = module
        self.world_size = dist.get_world_size()
        for tensor in module.state_dict().values():
            dist.broadcast(tensor, src=0)

    def forward(self, *args, **kwargs):
        return self.module(*args, **kwargs)

    @torch.no_grad()
    def synchronize_gradients_old(self):
        # Each rank must have gradients for the same parameters.
        for parameter in self.module.parameters():
            if parameter.grad is not None:
                dist.all_reduce(parameter.grad, op=dist.ReduceOp.SUM)
                parameter.grad.div_(self.world_size)

    @torch.no_grad()
    def synchronize_gradients(self):
        # Each rank must have gradients for the same parameters.
        gradients = [parameter.grad for parameter in self.module.parameters() if parameter.grad is not None]
        if not gradients:
            return
        flat = torch.cat([gradient.reshape(-1) for gradient in gradients])
        dist.all_reduce(flat, op=dist.ReduceOp.SUM)
        flat.div_(self.world_size)
        for gradient, chunk in zip(gradients, flat.split([gradient.numel() for gradient in gradients])):
            gradient.copy_(chunk.view_as(gradient))

def setup(rank, world_size):
    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = "29500"
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", rank=rank, world_size=world_size)


def distributed_train_step(
    rank, world_size, dataset, criterion, model_cls, model_cfg,
    optimizer_cls, optimizer_cfg, cfg
):
    setup(rank, world_size)
    device = f"cuda:{rank}"

    model = NaiveDDP(model_cls(**model_cfg).to(device))

    optimizer = optimizer_cls(model.parameters(), **optimizer_cfg)
    torch.manual_seed(42 + rank)

    for step in range(cfg.steps):
        x, y = get_batch(
            dataset, cfg.batch_size, cfg.context_length, device
        )

        optimizer.zero_grad()
        loss = criterion(model(x), y)
        loss.backward()

        model.synchronize_gradients()

        optimizer.step()

    if rank == 0:
        torch.save(model.module.state_dict(), "model.pt")

    dist.destroy_process_group()

class DDP(torch.nn.Module):
    def __init__(self, module: torch.nn.Module):
        super().__init__()
        self.module = module
        self.world_size = dist.get_world_size()
        for tensor in module.state_dict().values():
            dist.broadcast(tensor, src=0)
        self.handles = []
        for parameter in module.parameters():
            if parameter.requires_grad:
                parameter.register_post_accumulate_grad_hook(self.all_reduce_hook)

    def all_reduce_hook(self, parameter):
        gradient = parameter.grad
        handle = dist.all_reduce(gradient, op=dist.ReduceOp.SUM, async_op=True)
        self.handles.append((handle, gradient))

    def forward(self, *inputs, **kwargs):
        return self.module(*inputs, **kwargs)

    @torch.no_grad()
    def finish_gradient_synchronization(self):
        for handle, gradient in self.handles:
            handle.wait()
            gradient.div_(self.world_size)
        self.handles.clear()

class OptimizerSharder(torch.optim.Optimizer):
    def __init__(self, params, optimizer_cls: Type[torch.optim.Optimizer], **kwargs):
        self.world_size = dist.get_world_size()
        self.rank = dist.get_rank()
        self._local_groups = []
        super().__init__(params, kwargs)
        self.optim = optimizer_cls(self._local_groups, **kwargs)

    def add_param_group(self, param_group: dict[str, Any]):
        super().add_param_group(param_group)
        params = param_group["params"]
        rank = self.rank
        t_spans = len(params) // self.world_size

        if rank == self.world_size - 1:
            local_group = {**param_group, "params": params[rank * t_spans:]}
        else:
            local_group = {**param_group, "params": params[rank * t_spans:(rank + 1) * t_spans]}
        
        if hasattr(self, "optim"):
            self.optim.add_param_group(local_group)
        else:
            self._local_groups.append(local_group)

    def step(self, closure=None, **kwargs):
        loss = self.optim.step(closure=closure, **kwargs)
        with torch.no_grad():
            for group in self.param_groups:
                params = group["params"]
                t_spans = len(params) // self.world_size
                for index, parameter in enumerate(params):
                    owner = min(index // t_spans, self.world_size - 1) if t_spans else self.world_size - 1
                    dist.broadcast(parameter, src=owner)
        return loss

class FSDP(nn.Module):
    def __init__(
        self,
        module: nn.Module,
        compute_dtype: torch.dtype | None = None,
    ):
        super().__init__()

        self.world_size = dist.get_world_size()
        self.rank = dist.get_rank()
        self.module = module
        self.c_dtype = compute_dtype

        self.handles = {}
        self.shapes = {}
        self.grad_handles = []

        self.layers = [
            m for m in module.modules()
            if isinstance(m, (Linear, Embedding, nn.Linear, nn.Embedding))
        ]

        self.layer_indices = {
            m: i for i, m in enumerate(self.layers)
        }

        for parameter in module.parameters():
            dist.broadcast(parameter.detach(), src=0)

        for layer in self.layers:
            for name, parameter in list(
                layer.named_parameters(recurse=False)
            ):
                self.shapes[(layer, name)] = parameter.shape
                self.handles[(layer, name)] = None

                total = parameter.shape[-1]
                per_device = (
                    total + self.world_size - 1
                ) // self.world_size

                padded = torch.nn.functional.pad(
                    parameter.detach().float(),
                    (0, per_device * self.world_size - total)
                )

                start = self.rank * per_device
                end = start + per_device

                shard = nn.Parameter(
                    padded[..., start:end].clone(),
                    requires_grad=parameter.requires_grad
                )

                layer.register_parameter(name, shard)

            # Take over Linear / Embedding forward
            layer.forward = self.wrap_forward(layer)

    def gather(self, layer, *, compute=True):
        for name, parameter in layer.named_parameters(recurse=False):
            key = (layer, name)

            if self.handles[key] is not None:
                continue

            shard = parameter.detach()

            if compute and self.c_dtype is not None:
                shard = shard.to(self.c_dtype)

            shard = shard.contiguous()

            gathered = [
                torch.empty_like(shard)
                for _ in range(self.world_size)
            ]

            handle = dist.all_gather(
                gathered, shard, async_op=True
            )

            self.handles[key] = (handle, gathered, shard)

    def wait(self, layer):
        weights = {}

        for name, parameter in layer.named_parameters(recurse=False):
            key = (layer, name)

            handle, gathered, _ = self.handles[key]
            handle.wait()

            full = torch.cat(gathered, dim=-1)
            full = full[..., :self.shapes[key][-1]]

            self.handles[key] = None
            weights[name] = full

        return weights

    def reduce_scatter(self, grad, shard):
        # Restore padding removed during all-gather
        total = shard.shape[-1] * self.world_size

        grad = torch.nn.functional.pad(
            grad.to(shard.dtype), (0, total - grad.shape[-1])
        )

        if dist.get_backend() == "gloo":
            handle = dist.all_reduce(grad, async_op=True)
            output = grad.chunk(self.world_size, dim=-1)[self.rank]
            self.grad_handles.append((handle, output, shard, grad))
            return

        chunks = [
            chunk.contiguous()
            for chunk in grad.chunk(self.world_size, dim=-1)
        ]

        output = torch.empty_like(
            shard, dtype=grad.dtype
        )

        handle = dist.reduce_scatter(
            output,
            chunks,
            op=dist.ReduceOp.SUM,
            async_op=True
        )

        self.grad_handles.append(
            (handle, output, shard, chunks)
        )

    def wrap_forward(self, layer):
        def compute(x, *shards):
            # Gather if not already prefetched
            self.gather(layer)
            weights = self.wait(layer)

            # During backward recomputation, register gradient hooks
            if torch.is_grad_enabled():
                for name, shard in layer.named_parameters(recurse=False):
                    if shard.requires_grad:
                        weight = weights[name]
                        weight.requires_grad_(True)

                        def grad_hook(grad, shard=shard):
                            self.reduce_scatter(grad, shard)

                        weight.register_hook(grad_hook)

            if isinstance(layer, (Linear, nn.Linear)):
                return torch.nn.functional.linear(
                    x.to(weights["weight"].dtype),
                    weights["weight"],
                    weights.get("bias")
                )

            elif isinstance(layer, Embedding):
                return weights["weight"][x, :]
            elif isinstance(layer, nn.Embedding):
                return torch.nn.functional.embedding(
                    x,
                    weights["weight"],
                    padding_idx=layer.padding_idx,
                    max_norm=layer.max_norm,
                    norm_type=layer.norm_type,
                    scale_grad_by_freq=layer.scale_grad_by_freq,
                    sparse=layer.sparse
                )

        def forward(x):
            if torch.is_grad_enabled():
                # Shards are passed so checkpoint has differentiable
                # inputs even when x contains integer token IDs.
                output = checkpoint(
                    compute,
                    x,
                    *layer.parameters(recurse=False),
                    use_reentrant=True
                )
            else:
                output = compute(x)

            # Forward completed: prefetch two layers ahead
            idx = self.layer_indices[layer]

            if idx + 2 < len(self.layers):
                self.gather(self.layers[idx + 2])

            return output

        return forward

    def forward(self, *inputs, **kwargs):
        # Bootstrap the first two layers
        for layer in self.layers[:2]:
            self.gather(layer)

        output = self.module(*inputs, **kwargs)

        # Release any unused prefetched weights
        for key, pending in self.handles.items():
            if pending is not None:
                pending[0].wait()
                self.handles[key] = None

        return output

    def finish_gradient_synchronization(self):
        for handle, output, shard, _ in self.grad_handles:
            handle.wait()

            grad = output.float() / self.world_size

            if shard.grad is None:
                shard.grad = grad
            else:
                shard.grad.add_(grad)

        self.grad_handles.clear()

        layers = dict(self.module.named_modules())
        for name, parameter in self.module.named_parameters():
            path, _, param_name = name.rpartition(".")
            if (layers[path], param_name) not in self.shapes and parameter.grad is not None:
                dist.all_reduce(parameter.grad)
                parameter.grad.div_(self.world_size)

    @torch.no_grad()
    def gather_full_params(self):
        result = {name: parameter.detach().clone() for name, parameter in self.module.named_parameters()}
        for path, layer in self.module.named_modules():
            if layer in self.layer_indices:
                self.gather(layer, compute=False)
                for name, weight in self.wait(layer).items():
                    result[f"{path}.{name}" if path else name] = weight
        return result








