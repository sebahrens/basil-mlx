"""BF16 MLX inference with the MLP residual fused into the next AdaLN."""

import math

import mlx.core as mx
import mlx.nn as nn

from fused_mlx import FusedEngine, fused_adaln, fused_qkv


_biased_gelu = mx.fast.metal_kernel(
    name="basil_biased_gelu_bf16",
    input_names=["projection", "bias", "table"],
    output_names=["activation"],
    source="""
    const uint i = thread_position_in_grid.x;
    const T biased = T(float(projection[i]) + float(bias[i % Width]));
    activation[i] = table[as_type<ushort>(biased)];
    """,
)


def gelu_table():
    """Evaluate the existing approximation over the BF16 bit patterns."""
    values = mx.arange(1 << 16).astype(mx.uint16).view(mx.bfloat16)
    return nn.gelu_approx(values)


def biased_gelu(projection, bias, table):
    return _biased_gelu(
        inputs=[projection, bias, table],
        template=[("T", projection.dtype), ("Width", projection.shape[-1])],
        grid=(projection.size, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[projection.shape],
        output_dtypes=[projection.dtype],
    )[0]


_mlp_residual_adaln = mx.fast.metal_kernel(
    name="basil_mlp_residual_adaln",
    input_names=["x", "projection", "bias", "gate", "weight", "scale", "shift"],
    output_names=["normalized", "residual"],
    ensure_row_contiguous=False,
    source="""
    const uint row = threadgroup_position_in_grid.x;
    const uint local = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint simd = simdgroup_index_in_threadgroup;
    const uint batch = row / x_shape[1];
    const uint token = row % x_shape[1];
    const uint x_base = batch * x_strides[0] + token * x_strides[1];
    const uint p_base = batch * projection_strides[0] + token * projection_strides[1];
    const uint out_base = row * 2048;
    const uint start = local * 8;
    threadgroup float means[8];
    threadgroup float variances[8];
    float samples[8];

    // Keep the rounding of the separate BF16 bias, gate and residual.
    float sum = 0;
    for (uint offset = 0; offset < 8; ++offset) {
        const uint col = start + offset;
        const float input = float(x[x_base + col * x_strides[2]]);
        const float projected = float(projection[p_base + col * projection_strides[2]]);
        const float b = float(bias[col * bias_strides[0]]);
        const float g = float(gate[batch * gate_strides[0] + col * gate_strides[2]]);
        const T biased = T(projected + b);
        const T gated = T(float(biased) * g);
        const T updated = T(input + float(gated));
        residual[out_base + col] = updated;
        samples[offset] = float(updated);
        sum += samples[offset];
    }

    // Same two-pass reduction and eight columns per thread as fused_adaln.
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


def mlp_residual_adaln(x, pending, weight, scale, shift):
    """Apply AdaLN and return the BF16 hidden state with its pending residual."""
    return tuple(_mlp_residual_adaln(
        inputs=[x, *pending, weight, scale, shift],
        template=[("T", x.dtype)],
        grid=(x.shape[0] * x.shape[1] * 256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[x.shape, x.shape],
        output_dtypes=[x.dtype, x.dtype],
    ))


@mx.compile
def apply_mlp_residual(x, projection, bias, gate):
    """Materialize the residual before recurrent injection."""
    return x + gate * (projection + bias)


@mx.compile
def deep_fused_transformer(x, pending, mods, weights, rotary, cached_k, cached_v, table, write):
    shift, scale, gate, shift2, scale2, gate2 = mods
    norm1, qkv_weight, output_weight, norm2, up, up_bias, down, down_bias = weights
    batch, length, dim = x.shape
    if pending:
        z, x = mlp_residual_adaln(x, pending, norm1, scale, shift)
    else:
        z = fused_adaln(x, norm1, scale, shift)

    q, k, v = fused_qkv(z @ qkv_weight.T, rotary, cached_k, cached_v)
    z = mx.fast.scaled_dot_product_attention(q, k, v, scale=0.125)
    z = z.transpose(0, 2, 1, 3).reshape(batch, length, dim)
    z, x = fused_adaln(x, norm2, scale2, shift2, projection=z @ output_weight.T, gate=gate)
    projection = z @ up.T
    z = nn.gelu_approx(projection + up_bias) if table is None else biased_gelu(projection, up_bias, table)
    state = (x, (z @ down.T, down_bias, gate2))
    return (*state, k, v) if write else state


class DeepFusedEngine(FusedEngine):
    """Use one AdaLN dispatch for each incoming BF16 MLP residual and norm."""

    def __init__(self, *, checkpoint="base", grouped_modulation=True, gelu_lookup=True):
        super().__init__(checkpoint=checkpoint, fuse_adaln=True)
        self.gelu_table = gelu_table() if gelu_lookup else None
        if self.gelu_table is not None:
            mx.eval(self.gelu_table)
        self.modulation_weight = None
        if grouped_modulation:
            self._group_modulations()

    def _group_modulations(self):
        prefixes = [f"layers.{layer}." for layer in sorted({layer for layer, _ in self.schedule})]
        prefixes.append("norm.")
        weights = [self.w[prefix + "adaLN_modulation.weight"] for prefix in prefixes]
        biases = [self.w[prefix + "adaLN_modulation.bias"] for prefix in prefixes]
        self.modulation_weight = mx.concatenate(weights)
        self.modulation_bias = mx.concatenate(biases)
        mx.eval(self.modulation_weight, self.modulation_bias)
        self.modulation_slices = {}
        start = 0
        for prefix, weight in zip(prefixes, weights, strict=True):
            end = start + weight.shape[0]
            self.modulation_slices[prefix] = slice(start, end)
            # Keep the inherited single-layer entry point available using views
            # into the same evaluated parameters.
            self.w[prefix + "adaLN_modulation.weight"] = self.modulation_weight[start:end]
            self.w[prefix + "adaLN_modulation.bias"] = self.modulation_bias[start:end]
            start = end

    def backbone(self, tokens, offset, sigma, latent=None, write=False):
        x = self.w["tok_embeddings.embedding"][tokens]
        if latent is not None:
            x = x + self.norm("loophole_norm", latent)
        c = self.conditioning(sigma, x.dtype)
        if self.modulation_weight is None:
            modulation = self.modulation
        else:
            grouped = c @ self.modulation_weight.T + self.modulation_bias

            def modulation(prefix, _, chunks):
                return mx.split(grouped[..., self.modulation_slices[prefix]], chunks, axis=-1)

        rotate = self.rotary(offset, tokens.shape[1], x.dtype)
        mods = {}
        pending = ()
        for slot, (layer, iteration) in enumerate(self.schedule):
            if layer == 2:
                x = apply_mlp_residual(x, *pending)
                pending = ()
                if iteration == 0:
                    delta = nn.softplus(self.w["loop_write.gate"])
                    decay = mx.exp(-delta * mx.exp(self.w["loop_write.log_rate"]))
                    injection = delta * self.linear("loop_write.proj", x)
                    x = mx.random.normal(x.shape, dtype=x.dtype) / math.sqrt(self.hidden_size)
                x = decay * x + injection
            prefix = f"layers.{layer}."
            if layer not in mods:
                mods[layer] = modulation(prefix, c, 6)
            cached = self.cache[slot] or self.empty_cache
            result = deep_fused_transformer(
                x, pending, mods[layer], self.block_weights[prefix], rotate, *cached, self.gelu_table, write,
            )
            if write:
                x, pending, k, v = result
                self.cache[slot] = (k, v)
            else:
                x, pending = result

        shift, scale = modulation("norm.", c, 2)
        return mlp_residual_adaln(x, pending, self.w["norm.norm_final.weight"], scale, shift)
