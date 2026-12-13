"""Static FP16 ML Programs for the pinned Basil inference architecture."""

import math

import coremltools as ct
import numpy as np
from coremltools.converters.mil import Builder as mb
from coremltools.converters.mil.mil import types


def _linear(x, weight, path, name, *, bias=False):
    args = {"x": x, "weight": weight(path + ".weight"), "name": name}
    if bias:
        args["bias"] = weight(path + ".bias")
    return mb.linear(**args)


def _norm(x, weight, path):
    return mb.layer_norm(x=x, axes=[-1], gamma=weight(path + ".weight"), epsilon=np.float16(1e-5))


def _modulate(x, shift, scale):
    return mb.add(x=mb.mul(x=x, y=mb.add(x=scale, y=np.float16(1))), y=shift)


def _silu(x):
    return mb.mul(x=x, y=mb.sigmoid(x=x))


def stem_program(cfg, weight):
    hidden_shape = (1, cfg.block_size, cfg.dim)

    @mb.program(
        input_specs=[
            mb.TensorSpec((1, cfg.block_size), dtype=types.int32),
            mb.TensorSpec(hidden_shape, dtype=types.fp16),
            mb.TensorSpec((1, 1, 256), dtype=types.fp16),
        ],
        opset_version=ct.target.macOS15,
    )
    def program(tokens, latent, sigma_features):
        embeddings = mb.gather(x=weight("tok_embeddings.embedding"), indices=tokens, axis=0, name="token_lookup")
        hidden = mb.add(x=embeddings, y=_norm(latent, weight, "loophole_norm"), name="hidden")
        c = _silu(_linear(sigma_features, weight, "sigma_map.mlp.0", "sigma_in", bias=True))
        c = _silu(_linear(c, weight, "sigma_map.mlp.2", "sigma_out", bias=True))
        return hidden, mb.identity(x=c, name="conditioning")

    return program


def recurrence_program(cfg, weight):
    shape = (1, cfg.block_size, cfg.dim)
    gate = weight("loop_write.gate").astype(np.float32)
    delta = np.logaddexp(0.0, gate).astype(np.float16)

    @mb.program(
        input_specs=[mb.TensorSpec(shape, dtype=types.fp16), mb.TensorSpec(shape, dtype=types.fp16)],
        opset_version=ct.target.macOS15,
    )
    def program(prelude, noise):
        z = _linear(prelude, weight, "loop_write.proj", "loop_projection")
        write = mb.mul(x=z, y=delta, name="injection")
        state = mb.mul(x=noise, y=np.float16(1 / math.sqrt(cfg.dim)), name="loop_state")
        return write, state

    return program


def layer_program(cfg, weight, layer, prefix_capacity):
    block, dim, heads = cfg.block_size, cfg.dim, cfg.n_heads
    head_dim = dim // heads
    kv_shape = (1, heads, prefix_capacity, head_dim)
    hidden_shape = (1, block, dim)
    rotation_shape = (1, 1, block, head_dim // 2)
    inputs = [
        mb.TensorSpec(hidden_shape, dtype=types.fp16),
        mb.TensorSpec((1, 1, cfg.cond_dim), dtype=types.fp16),
        mb.TensorSpec(rotation_shape, dtype=types.fp16),
        mb.TensorSpec(rotation_shape, dtype=types.fp16),
        mb.TensorSpec(kv_shape, dtype=types.fp16),
        mb.TensorSpec(kv_shape, dtype=types.fp16),
        mb.TensorSpec((1, 1, 1, prefix_capacity + block), dtype=types.fp16),
    ]
    if layer == cfg.loop_layers[0]:
        inputs.append(mb.TensorSpec(hidden_shape, dtype=types.fp16))
        gate = weight("loop_write.gate").astype(np.float32)
        rate = np.exp(weight("loop_write.log_rate").astype(np.float32))
        decay = np.exp(-np.logaddexp(0.0, gate) * rate).astype(np.float16)

    path = f"layers.{layer}."

    def transform(hidden, conditioning, cos, sin, prefix_k, prefix_v, mask):
        def rotate(x, name):
            left, right = mb.split(x=x, num_splits=2, axis=-1)
            x1 = mb.sub(x=mb.mul(x=left, y=cos), y=mb.mul(x=right, y=sin))
            x2 = mb.add(x=mb.mul(x=right, y=cos), y=mb.mul(x=left, y=sin))
            return mb.concat(values=[x1, x2], axis=-1, name=name)

        def heads_first(x):
            x = mb.reshape(x=x, shape=(1, block, heads, head_dim))
            return mb.transpose(x=x, perm=[0, 2, 1, 3])

        mods = _linear(conditioning, weight, path + "adaLN_modulation", "adaln", bias=True)
        shift1, scale1, gate1, shift2, scale2, gate2 = mb.split(x=mods, num_splits=6, axis=-1)
        z = _modulate(_norm(hidden, weight, path + "norm1"), shift1, scale1)
        qkv = _linear(z, weight, path + "attn_qkv", "attention_qkv")
        q, k, v = [heads_first(x) for x in mb.split(x=qkv, num_splits=3, axis=-1)]
        q = rotate(q, "query")
        k = rotate(k, "key")
        v = mb.identity(x=v, name="value")
        all_k = mb.concat(values=[prefix_k, k], axis=2)
        all_v = mb.concat(values=[prefix_v, v], axis=2)
        z = mb.scaled_dot_product_attention(query=q, key=all_k, value=all_v, attn_mask=mask, name="attention")
        z = mb.reshape(x=mb.transpose(x=z, perm=[0, 2, 1, 3]), shape=hidden_shape)
        z = _linear(z, weight, path + "attn_out", "attention_out")
        hidden = mb.add(x=hidden, y=mb.mul(x=z, y=gate1))
        z = _modulate(_norm(hidden, weight, path + "norm2"), shift2, scale2)
        z = _linear(z, weight, path + "mlp.0", "mlp_in", bias=True)
        z = mb.gelu(x=z, mode="TANH_APPROXIMATION")
        z = _linear(z, weight, path + "mlp.2", "mlp_out", bias=True)
        return mb.add(x=hidden, y=mb.mul(x=z, y=gate2), name="output_hidden"), k, v

    if layer == cfg.loop_layers[0]:
        @mb.program(input_specs=inputs, opset_version=ct.target.macOS15)
        def program(hidden, conditioning, cos, sin, prefix_k, prefix_v, mask, injection):
            state = mb.add(x=mb.mul(x=hidden, y=decay), y=injection, name="recurrent_update")
            return transform(state, conditioning, cos, sin, prefix_k, prefix_v, mask)
    else:
        @mb.program(input_specs=inputs, opset_version=ct.target.macOS15)
        def program(hidden, conditioning, cos, sin, prefix_k, prefix_v, mask):
            return transform(hidden, conditioning, cos, sin, prefix_k, prefix_v, mask)

    return program


def output_program(cfg, weight):
    projection = weight("output.weight")

    @mb.program(
        input_specs=[
            mb.TensorSpec((1, cfg.block_size, cfg.dim), dtype=types.fp16),
            mb.TensorSpec((1, 1, cfg.cond_dim), dtype=types.fp16),
        ],
        opset_version=ct.target.macOS15,
    )
    def program(hidden, conditioning):
        mods = _linear(conditioning, weight, "norm.adaLN_modulation", "final_adaln", bias=True)
        shift, scale = mb.split(x=mods, num_splits=2, axis=-1)
        z = _modulate(_norm(hidden, weight, "norm.norm_final"), shift, scale)
        # Keep each output projection within the width of a Basil MLP.
        chunk = cfg.dim * cfg.mlp_ratio
        slices = [
            mb.linear(x=z, weight=projection[start:start + chunk], name=f"vocab_{start}")
            for start in range(0, cfg.vocab_size, chunk)
        ]
        return mb.concat(values=slices, axis=-1, name="logits")

    return program
