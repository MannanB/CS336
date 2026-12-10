import triton
import triton.language as tl
import torch

@triton.jit
def flash_fwd_kernel(
        Q_ptr, K_ptr, V_ptr,
        O_ptr, L_ptr,
        stride_qb, stride_qq, stride_qd,
        stride_kb, stride_kk, stride_kd,
        stride_vb, stride_vk, stride_vd,
        stride_ob, stride_oq, stride_od,
        stride_lb, stride_lq,
        N_QUERIES, N_KEYS,
        scale,
        D: tl.constexpr,
        Q_TILE_SIZE: tl.constexpr,
        K_TILE_SIZE: tl.constexpr,
        IS_CAUSAL: tl.constexpr,
    ):
    # Program indices
    query_tile_index = tl.program_id(0)
    batch_index = tl.program_id(1)
    # Offset each pointer with the corresponding batch index
    # multiplied with the batch stride for each tensor
    Q_block_ptr = tl.make_block_ptr(
            Q_ptr + batch_index * stride_qb,
            shape=(N_QUERIES, D),
            strides=(stride_qq, stride_qd),
            offsets=(query_tile_index * Q_TILE_SIZE, 0),
            block_shape=(Q_TILE_SIZE, D),
            order=(1, 0),
        )

    o_accumulator = tl.zeros((Q_TILE_SIZE, D), dtype=tl.float32)
    l_accumulator = tl.zeros((Q_TILE_SIZE,), dtype=tl.float32)
    m_accumulator = tl.full((Q_TILE_SIZE,), float("-inf"), dtype=tl.float32)

    q = tl.load(Q_block_ptr, boundary_check=(0,), padding_option="zero")
    query_indices = query_tile_index * Q_TILE_SIZE + tl.arange(0, Q_TILE_SIZE)
    key_limit = N_KEYS
    if IS_CAUSAL:
        key_limit = tl.minimum(key_limit, (query_tile_index + 1) * Q_TILE_SIZE)
    for j in range(0, tl.cdiv(key_limit, K_TILE_SIZE)):
        # Load a tile of K and V
        K_block_ptr = tl.make_block_ptr(
                K_ptr + batch_index * stride_kb,
                shape=(N_KEYS, D),
                strides=(stride_kk, stride_kd),
                offsets=(j * K_TILE_SIZE, 0),
                block_shape=(K_TILE_SIZE, D),
                order=(1, 0),
            )
        V_block_ptr = tl.make_block_ptr(
                V_ptr + batch_index * stride_vb,
                shape=(N_KEYS, D),
                strides=(stride_vk, stride_vd),
                offsets=(j * K_TILE_SIZE, 0),
                block_shape=(K_TILE_SIZE, D),
                order=(1, 0),
            )

        k = tl.load(K_block_ptr, boundary_check=(0,), padding_option="zero")
        v = tl.load(V_block_ptr, boundary_check=(0,), padding_option="zero")
        key_indices = j * K_TILE_SIZE + tl.arange(0, K_TILE_SIZE)
        valid = key_indices[None, :] < N_KEYS
        if IS_CAUSAL:
            valid = valid & (query_indices[:, None] >= key_indices[None, :])
        s_tile = tl.dot(q, tl.trans(k), input_precision="tf32x3") * scale
        s_tile = tl.where(valid, s_tile, float("-inf"))

        new_max = tl.maximum(m_accumulator, tl.max(s_tile, 1))
        shift = tl.exp(m_accumulator - new_max)
        m_accumulator = new_max

        partial_softmax = tl.exp(s_tile - m_accumulator[:, None])

        l_accumulator = shift * l_accumulator + tl.sum(partial_softmax, 1)

        o_accumulator = shift[:, None] * o_accumulator + tl.dot(partial_softmax.to(v.dtype), v, input_precision="tf32x3")

    # Write the output tile to global memory
    O_block_ptr = tl.make_block_ptr(
            O_ptr + batch_index * stride_ob,
            shape=(N_QUERIES, D),
            strides=(stride_oq, stride_od),
            offsets=(query_tile_index * Q_TILE_SIZE, 0),
            block_shape=(Q_TILE_SIZE, D),
            order=(1, 0),
        )
    L_block_ptr = tl.make_block_ptr(
            L_ptr + batch_index * stride_lb,
            shape=(N_QUERIES,),
            strides=(stride_lq,),
            offsets=(query_tile_index * Q_TILE_SIZE,),
            block_shape=(Q_TILE_SIZE,),
            order=(0,),
        )
    
    tl.store(O_block_ptr, (o_accumulator / l_accumulator[:, None]).to(O_ptr.dtype.element_ty), boundary_check=(0,))
    tl.store(L_block_ptr, m_accumulator + tl.log(l_accumulator), boundary_check=(0,))



class CausalSelfAttention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, Q, K, V, is_causal=False):
        batch_size, n_queries, width = Q.shape
        output = torch.empty_like(Q)
        lse = torch.empty((batch_size, n_queries), device=Q.device, dtype=torch.float32)
        q_tile = 32 if width == 128 else 64
        k_tile = 32 if width >= 64 else 64
        scale = width ** -0.5
        flash_fwd_kernel[(triton.cdiv(n_queries, q_tile), batch_size)](
            Q, K, V, output, lse,
            *Q.stride(), *K.stride(), *V.stride(), *output.stride(), *lse.stride(),
            n_queries, K.shape[1], scale,
            D=width, Q_TILE_SIZE=q_tile, K_TILE_SIZE=k_tile, IS_CAUSAL=is_causal,
            num_stages=1,
        )
        ctx.save_for_backward(Q, K, V, output, lse)
        ctx.is_causal = is_causal
        ctx.scale = scale
        return output

    @staticmethod
    def backward(ctx, grad_output):
        Q, K, V, output, lse = ctx.saved_tensors
        q, k, v, grad_output = (tensor.float() for tensor in (Q, K, V, grad_output))
        dq, dk, dv = (torch.zeros_like(tensor) for tensor in (q, k, v))
        correction = (grad_output * output.float()).sum(dim=-1, keepdim=True)
        key_positions = torch.arange(k.shape[1], device=k.device)
        # Recompute probabilities in query chunks to bound backward scratch space.
        for start in range(0, q.shape[1], 512):
            end = min(start + 512, q.shape[1])
            key_end = min(end, k.shape[1]) if ctx.is_causal else k.shape[1]
            q_chunk, k_chunk, v_chunk = q[:, start:end], k[:, :key_end], v[:, :key_end]
            grad = grad_output[:, start:end]
            scores = (q_chunk @ k_chunk.transpose(-2, -1)) * ctx.scale
            if ctx.is_causal:
                query_positions = torch.arange(start, end, device=q.device)
                scores.masked_fill_(query_positions[:, None] < key_positions[:key_end], -torch.inf)
            probabilities = torch.exp(scores - lse[:, start:end, None])
            grad_scores = probabilities * (grad @ v_chunk.transpose(-2, -1) - correction[:, start:end])
            dq[:, start:end] = (grad_scores @ k_chunk) * ctx.scale
            dk[:, :key_end].add_(grad_scores.transpose(-2, -1) @ q_chunk, alpha=ctx.scale)
            dv[:, :key_end].add_(probabilities.transpose(-2, -1) @ grad)
        return dq.to(Q.dtype), dk.to(K.dtype), dv.to(V.dtype), None
