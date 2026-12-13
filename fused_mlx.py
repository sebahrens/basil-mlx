"""Opt-in compiled MLX transformer with fused Metal attention preparation."""

import mlx.core as mx
import mlx.nn as nn

from fast_mlx import FastEngine


_qkv_kernel = mx.fast.metal_kernel(
    name="basil_prepare_attention",
    input_names=["qkv", "cos", "sin", "cached_k", "cached_v"],
    output_names=["query", "key", "value"],
    source="""
    const uint length = qkv_shape[1];
    const uint past = cached_k_shape[2];
    const uint total = past + length;
    const uint pairs = total * Heads * Half;
    const uint pair = thread_position_in_grid.x;
    const uint d = pair % Half;
    const uint token = (pair / Half) % total;
    const uint head = (pair / (total * Half)) % Heads;
    const uint batch = pair / pairs;
    const uint kv_out = pair / Half * (2 * Half) + d;

    if (token < past) {
        // A cache slot is shared across all verifier rows.
        const uint kv_in = (head * past + token) * (2 * Half) + d;
        key[kv_out] = cached_k[kv_in];
        key[kv_out + Half] = cached_k[kv_in + Half];
        value[kv_out] = cached_v[kv_in];
        value[kv_out + Half] = cached_v[kv_in + Half];
        return;
    }

    const uint col = token - past;
    const uint q_in = (((batch * length + col) * 3) * Heads + head) * (2 * Half) + d;
    const uint k_in = q_in + Heads * (2 * Half);
    const uint v_in = k_in + Heads * (2 * Half);
    const uint q_out = ((batch * Heads + head) * length + col) * (2 * Half) + d;
    const float c = float(cos[col * Half + d]);
    const float s = float(sin[col * Half + d]);
    const float q_left = float(qkv[q_in]), q_right = float(qkv[q_in + Half]);
    const float k_left = float(qkv[k_in]), k_right = float(qkv[k_in + Half]);

    // The separate MLX products round to BF16 before the add or subtract.
    query[q_out] = T(float(T(q_left * c)) - float(T(q_right * s)));
    query[q_out + Half] = T(float(T(q_right * c)) + float(T(q_left * s)));
    key[kv_out] = T(float(T(k_left * c)) - float(T(k_right * s)));
    key[kv_out + Half] = T(float(T(k_right * c)) + float(T(k_left * s)));
    value[kv_out] = qkv[v_in];
    value[kv_out + Half] = qkv[v_in + Half];
    """,
)


def fused_qkv(qkv, rotary, cached_k, cached_v):
    """Prepare projected QKV and append the shared K/V cache in one dispatch."""
    batch, length, _ = qkv.shape
    _, heads, past, head_dim = cached_k.shape
    total = past + length
    half = head_dim // 2
    return _qkv_kernel(
        inputs=[qkv, *rotary, cached_k, cached_v],
        template=[("T", qkv.dtype), ("Heads", heads), ("Half", half)],
        grid=(batch * heads * total * half, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(batch, heads, length, head_dim), (batch, heads, total, head_dim),
                       (batch, heads, total, head_dim)],
        output_dtypes=[qkv.dtype] * 3,
    )



_adaln_kernel = mx.fast.metal_kernel(
    name="basil_adaln",
    input_names=["x", "weight", "scale", "shift", "projection", "gate"],
    output_names=["normalized", "residual"],
    ensure_row_contiguous=False,
    source="""
    // Match MLX 0.32.5 layer_norm reduction order for a 2048-channel row.
    // MLX source: https://github.com/ml-explore/mlx/blob/v0.32.5/mlx/backend/metal/kernels/layer_norm.metal
    const uint row = threadgroup_position_in_grid.x;
    const uint local = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint simd = simdgroup_index_in_threadgroup;
    const uint batch = row / x_shape[1];
    const uint token = row % x_shape[1];
    const uint start = local * 8;
    const uint x_base = batch * x_strides[0] + token * x_strides[1];
    const uint p_base = batch * projection_strides[0] + token * projection_strides[1];
    const uint out_base = row * 2048;
    threadgroup float means[8];
    threadgroup float variances[8];
    float samples[8];

    float sum = 0;
    for (uint offset = 0; offset < 8; ++offset) {
        const uint col = start + offset;
        float value = float(x[x_base + col * x_strides[2]]);
        if (AddResidual) {
            const float projected = float(projection[p_base + col * projection_strides[2]]);
            const float gated = float(gate[batch * gate_strides[0] + col * gate_strides[2]]);
            const T rounded = T(value + float(T(gated * projected)));
            residual[out_base + col] = rounded;
            value = float(rounded);
        }
        samples[offset] = value;
        sum += value;
    }
    const float partial_sum = simd_sum(sum);
    if (lane == 0) means[simd] = partial_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float mean = simd_sum(lane < 8 ? means[lane] : 0) / 2048;

    float squares = 0;
    for (uint offset = 0; offset < 8; ++offset) {
        samples[offset] -= mean;
        squares = fma(samples[offset], samples[offset], squares);
    }
    const float partial_squares = simd_sum(squares);
    if (lane == 0) variances[simd] = partial_squares;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = metal::precise::rsqrt(simd_sum(lane < 8 ? variances[lane] : 0) / 2048 + 1e-5f);

    for (uint offset = 0; offset < 8; ++offset) {
        const uint col = start + offset;
        const float w = float(weight[col * weight_strides[0]]);
        const float s = float(scale[batch * scale_strides[0] + col * scale_strides[2]]);
        const float b = float(shift[batch * shift_strides[0] + col * shift_strides[2]]);
        const T norm = T(float(T(samples[offset] * inv)) * w);
        const T scaled = T(float(norm) * float(T(1.0f + s)));
        normalized[out_base + col] = T(float(scaled) + b);
    }
    """,
)


def fused_adaln(x, weight, scale, shift, *, projection=None, gate=None):
    """Apply 2048-channel AdaLN, optionally consuming a gated residual."""
    add_residual = projection is not None
    if x.shape[-1] != 2048 or add_residual != (gate is not None):
        raise ValueError("fused AdaLN requires 2048 channels and both residual inputs when enabled")
    norm, residual = _adaln_kernel(
        inputs=[x, weight, scale, shift, x if projection is None else projection,
                scale if gate is None else gate],
        template=[("T", x.dtype), ("AddResidual", add_residual)],
        grid=(x.shape[0] * x.shape[1] * 256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[x.shape, x.shape if add_residual else (0,)],
        output_dtypes=[x.dtype, x.dtype],
    )
    return (norm, residual) if add_residual else norm


@mx.compile
def fused_transformer(x, mods, weights, rotary, cached_k, cached_v, write, fuse_adaln=False):
    """Run the compiled transformer using fused attention input preparation."""
    shift, scale, gate, shift2, scale2, gate2 = mods
    norm1, qkv_weight, output_weight, norm2, up, up_bias, down, down_bias = weights
    batch, length, dim = x.shape
    if fuse_adaln:
        z = fused_adaln(x, norm1, scale, shift)
    else:
        z = mx.fast.layer_norm(x, norm1, None, 1e-5) * (1 + scale) + shift
    q, k, v = fused_qkv(z @ qkv_weight.T, rotary, cached_k, cached_v)
    z = mx.fast.scaled_dot_product_attention(q, k, v, scale=0.125)
    z = z.transpose(0, 2, 1, 3).reshape(batch, length, dim)
    projected = z @ output_weight.T
    if fuse_adaln:
        z, x = fused_adaln(x, norm2, scale2, shift2, projection=projected, gate=gate)
    else:
        x = x + gate * projected
        z = mx.fast.layer_norm(x, norm2, None, 1e-5) * (1 + scale2) + shift2
    z = nn.gelu_approx(z @ up.T + up_bias)
    x = x + gate2 * (z @ down.T + down_bias)
    return (x, k, v) if write else x


class FusedEngine(FastEngine):
    """FastEngine variant with fused Metal attention input preparation."""

    def __init__(self, *, checkpoint="base", fuse_adaln=False):
        super().__init__(checkpoint=checkpoint)
        self.fuse_adaln = fuse_adaln

    def transform(self, slot, prefix, x, mods, rotate, write):
        cached = self.cache[slot] or self.empty_cache
        result = fused_transformer(
            x, mods, self.block_weights[prefix], rotate, *cached, write, self.fuse_adaln,
        )
        if write:
            x, k, v = result
            self.cache[slot] = (k, v)
            return x
        return result
