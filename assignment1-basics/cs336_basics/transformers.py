import torch.nn as nn
import torch

from collections.abc import Callable, Iterable
from typing import Optional
import torch
import math
import numpy as np

class Linear(nn.Module):
    def __init__(self, in_features, out_features, device=None, dtype=None):
        super().__init__()

        self.weights = nn.Parameter(torch.empty(out_features, in_features, device=device, dtype=dtype))

        std = math.sqrt(2 / (in_features + out_features))
        nn.init.trunc_normal_(self.weights, mean=0, std=std, a=-3 * std, b=3 * std)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x @ self.weights.T


class Embedding(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, device=None, dtype=None):
        super().__init__()

        self.weights = nn.Parameter(torch.empty(num_embeddings, embedding_dim, device=device, dtype=dtype))

        std = 1
        nn.init.trunc_normal_(self.weights, mean=0, std=std, a=-3 * std, b=3 * std)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        return self.weights[token_ids]


class RMSNorm(nn.Module):
    def __init__(self, d_model: int, eps: float = 1e-5, device=None, dtype=None):
        super().__init__()

        self.gains = nn.Parameter(torch.ones(d_model, device=device, dtype=dtype))

        self.d_model = d_model
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        in_dtype = x.dtype
        x = x.to(torch.float32)

        rms = torch.sqrt(torch.sum(x*x, dim=-1, keepdim=True) / self.d_model + self.eps)
        result = x / rms * self.gains
      
        return result.to(in_dtype)

class SwiGLU(nn.Module):
    def __init__(self, d_model: int, d_ff: int, device=None, dtype=None):
        super().__init__()

        self.w1 = Linear(d_model, d_ff, device=device, dtype=dtype)
        self.w2 = Linear(d_ff, d_model, device=device, dtype=dtype)
        self.w3 = Linear(d_model, d_ff, device=device, dtype=dtype)

        self.d_model = d_model
        self.d_ff = d_ff

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate = self.w3(x)
        x = self.w1(x)
        # SiLU
        x = x * torch.sigmoid(x)
        # GLU
        x = x * gate
        x = self.w2(x)
        return x

class RoPE(nn.Module):
    def __init__(self, theta: float, d_k: int, max_seq_len: int, device=None):
        super().__init__()

        positions = torch.arange(max_seq_len, device=device, dtype=torch.float32)
        pair_dims = torch.arange(0, d_k, 2, device=device, dtype=torch.float32)
        angles = torch.outer(positions, theta ** (-pair_dims / d_k))
        self.register_buffer("cos", angles.cos(), persistent=False)
        self.register_buffer("sin", angles.sin(), persistent=False)

    def forward(self, x: torch.Tensor, token_positions: torch.Tensor) -> torch.Tensor:
        cos = self.cos[token_positions]
        sin = self.sin[token_positions]
        even, odd = x[..., ::2], x[..., 1::2]
        rotated = torch.stack((even * cos - odd * sin, even * sin + odd * cos), dim=-1)
        return rotated.flatten(-2).to(x.dtype)

def softmax(x: torch.Tensor, dim=0):
    x = x - x.amax(dim=dim, keepdim=True)
    x = torch.exp(x)
    x = x / x.sum(dim=dim, keepdim=True)
    return x


def sdpa(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, d_k: int, mask: torch.Tensor = None):
    raw_scores = q @ k.transpose(-2, -1) / (d_k ** 0.5)

    if mask is not None:
        raw_scores = raw_scores.masked_fill(~mask, -torch.inf)

    return softmax(raw_scores, dim=-1) @ v

class MultiHeadAttention(nn.Module):
    def __init__(self, d_model: int, num_heads: int, rope: RoPE=None, device=None, dtype=None):
        super().__init__()

        self.d_model = d_model
        self.num_heads = num_heads

        self.qw = Linear(d_model, d_model, device=device, dtype=dtype)
        self.kw = Linear(d_model, d_model, device=device, dtype=dtype)
        self.vw = Linear(d_model, d_model, device=device, dtype=dtype)

        self.ow = Linear(d_model, d_model, device=device, dtype=dtype)

        self.rope = rope

    def forward(self, x: torch.Tensor, tok_positions: torch.Tensor = None) -> torch.Tensor:
        seq_len = x.shape[-2]
        mask = torch.ones(seq_len, seq_len, dtype=torch.bool, device=x.device).tril()
        d_head = self.d_model // self.num_heads
        head_shape = (self.num_heads, d_head)
        q = self.qw(x).unflatten(-1, head_shape).transpose(-2, -3)
        k = self.kw(x).unflatten(-1, head_shape).transpose(-2, -3)
        v = self.vw(x).unflatten(-1, head_shape).transpose(-2, -3)

        if self.rope is not None:
            if tok_positions is None:
                tok_positions = torch.arange(seq_len, device=x.device)
            positions = tok_positions.unsqueeze(-2)
            q = self.rope(q, positions)
            k = self.rope(k, positions)

        heads = sdpa(q, k, v, d_head, mask)
        return self.ow(heads.transpose(-2, -3).flatten(-2))


class SiLUFeedForward(nn.Module):
    def __init__(self, d_model, device=None, dtype=None):
        super().__init__()
        self.w1 = Linear(d_model, 4 * d_model, device=device, dtype=dtype)
        self.w2 = Linear(4 * d_model, d_model, device=device, dtype=dtype)

    def forward(self, x):
        x = self.w1(x)
        return self.w2(x * torch.sigmoid(x))


class TransformerBlock(nn.Module):
    def __init__(self, d_model: int, num_heads: int, d_ff: int, rope: RoPE | None,
                 device=None, dtype=None, *, norm="pre", ffn="swiglu"):
        super().__init__()
        self.norm = norm
        self.attn = MultiHeadAttention(d_model, num_heads, rope, device=device, dtype=dtype)
        if ffn == "silu":
            self.swiglu = SiLUFeedForward(d_model, device=device, dtype=dtype)
        else:
            self.swiglu = SwiGLU(d_model, d_ff, device=device, dtype=dtype)
        self.rmsnorm1 = nn.Identity() if norm == "none" else RMSNorm(d_model, device=device, dtype=dtype)
        self.rmsnorm2 = nn.Identity() if norm == "none" else RMSNorm(d_model, device=device, dtype=dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.norm == "post":
            x = self.rmsnorm1(x + self.attn(x))
            return self.rmsnorm2(x + self.swiglu(x))
        x = x + self.attn(self.rmsnorm1(x))
        return x + self.swiglu(self.rmsnorm2(x))


class TransformerLM(nn.Module):
    def __init__(self, vocab_size: int, context_length: int, num_layers: int, theta: float,
                 d_model: int, num_heads: int, d_ff: int, device=None, dtype=None,
                 *, norm="pre", ffn="swiglu", use_rope=True):
        super().__init__()
        self.context_length = context_length
        self.embedding = Embedding(vocab_size, d_model, device=device, dtype=dtype)
        self.rope = RoPE(theta, d_model // num_heads, context_length, device=device) if use_rope else None
        self.blocks = nn.ModuleList(
            TransformerBlock(d_model, num_heads, d_ff, self.rope, device=device, dtype=dtype, norm=norm, ffn=ffn)
            for _ in range(num_layers)
        )
        self.rmsnorm = nn.Identity() if norm == "none" else RMSNorm(d_model, device=device, dtype=dtype)
        self.head = Linear(d_model, vocab_size, device=device, dtype=dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.embedding(x)
        for block in self.blocks:
            x = block(x)
        return self.head(self.rmsnorm(x))


@torch.inference_mode()
def generate(model: TransformerLM, prompt: torch.Tensor, eos_token_id: int,
             max_new_tokens: int = 256, temperature: float = 1.0, top_p: float = 1.0) -> torch.Tensor:
    """Sample a completion from a one-dimensional prompt, including EOS if sampled."""
    if prompt.ndim != 1 or prompt.numel() == 0:
        raise ValueError("prompt must contain at least one token")
    if temperature <= 0 or not 0 < top_p <= 1 or max_new_tokens < 0:
        raise ValueError("expected positive temperature, 0 < top_p <= 1, and nonnegative max_new_tokens")

    tokens = prompt
    for _ in range(max_new_tokens):
        logits = model(tokens[-model.context_length:].unsqueeze(0))[0, -1]
        probabilities = softmax(logits.float() / temperature, dim=-1)
        if top_p < 1:
            probabilities, indices = probabilities.sort(descending=True)
            previous_mass = torch.cat((probabilities.new_zeros(1), probabilities.cumsum(-1)[:-1]))
            probabilities = probabilities.masked_fill(previous_mass >= top_p, 0)
            token = indices[torch.multinomial(probabilities, 1)]
        else:
            token = torch.multinomial(probabilities, 1)
        tokens = torch.cat((tokens, token))
        if token.item() == eos_token_id:
            break
    return tokens[prompt.numel():]


def crossEntropy(predicted: torch.Tensor, targets: torch.Tensor):
    shifted = predicted - predicted.amax(dim=-1, keepdim=True)
    
    log_sum_exp = shifted.exp().sum(dim=-1).log()
    target_logits = shifted.gather(
            dim=-1, index=targets.unsqueeze(-1)
        ).squeeze(-1)

    return (log_sum_exp - target_logits).mean()


class AdamW(torch.optim.Optimizer):
    def __init__(
        self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01
    ):
        if lr < 0:
            raise ValueError(f"Invalid learning rate: {lr}")

        defaults = {
            "lr": lr,
            "betas": betas,
            "eps": eps,
            "weight_decay": weight_decay
        }

        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure: Optional[Callable] = None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group["lr"]
            beta1, beta2 = group["betas"]
            eps = group["eps"]
            wd = group["weight_decay"]

            for p in group["params"]:
                if p.grad is None:
                    continue

                state = self.state[p]

                if len(state) == 0:
                    state["t"] = 0
                    state["m"] = torch.zeros_like(p)
                    state["v"] = torch.zeros_like(p)

                state["t"] += 1
                t = state["t"]
                m = state["m"]
                v = state["v"]
                grad = p.grad

                alpha_t = lr * math.sqrt(1 - beta2**t) / (1 - beta1**t)

                p -= lr * wd * p

                m.mul_(beta1).add_((1 - beta1) * grad)
                v.mul_(beta2).add_((1 - beta2) * grad.square())

                p -= alpha_t * m / (v.sqrt() + eps)

        return loss


def get_lr_cosine_schedule(
    it: int,
    max_learning_rate: float,
    min_learning_rate: float,
    warmup_iters: int,
    cosine_cycle_iters: int,
) -> float:
    if it < warmup_iters:
        return max_learning_rate * (it / warmup_iters)
    if it >= cosine_cycle_iters:
        return min_learning_rate

    progress = (it - warmup_iters) / (cosine_cycle_iters - warmup_iters)
    cosine_weight = (1 + math.cos(math.pi * progress)) / 2
    return min_learning_rate + cosine_weight * (max_learning_rate - min_learning_rate)


@torch.no_grad()
def gradient_clipping(parameters: Iterable[nn.Parameter], max_l2_norm: float) -> None:
    grads = [parameter.grad for parameter in parameters if parameter.grad is not None]
    if not grads:
        return

    device = grads[0].device
    norms = torch.stack([torch.linalg.vector_norm(grad).to(device) for grad in grads])
    total_norm = torch.linalg.vector_norm(norms)
    scale = torch.where(total_norm < max_l2_norm, 1.0, max_l2_norm / (total_norm + 1e-6))
    for grad in grads:
        grad.mul_(scale.to(grad.device))


def get_batch(
    dataset: np.ndarray, batch_size: int, context_length: int, device: str,
    *, rng: np.random.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    high = len(dataset) - context_length
    starts = np.random.randint(high, size=batch_size) if rng is None else rng.integers(high, size=batch_size)
    indices = starts[:, None] + np.arange(context_length + 1)
    tokens = torch.as_tensor(dataset[indices].astype(np.int64, copy=False), device=device)
    return tokens[:, :-1], tokens[:, 1:]


def save_checkpoint(model: nn.Module, optimizer: torch.optim.Optimizer, iteration: int, out) -> None:
    torch.save({
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "iteration": iteration,
    }, out)


def load_checkpoint(src, model: nn.Module, optimizer: torch.optim.Optimizer) -> int:
    checkpoint = torch.load(src, map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["model"])
    optimizer.load_state_dict(checkpoint["optimizer"])
    return checkpoint["iteration"]
