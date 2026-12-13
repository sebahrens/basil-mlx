"""BF16 MLX engine for the pinned Basil-1B and Basil-1B-TSD checkpoints."""
import argparse
import math
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from types import MappingProxyType

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import torch
from huggingface_hub import snapshot_download
from huggingface_hub.errors import HfHubHTTPError

from basil_infer import generate
from basil_infer.formatting import ChatTokenizer
from basil_infer.model import BasilConfig, BasilInference, BasilModel

@dataclass(frozen=True)
class Checkpoint:
    name: str
    repo_id: str
    revision: str


CHECKPOINTS = MappingProxyType({
    "base": Checkpoint("base", "Rhine-AI/basil-1b", "4a6f256d268118832c62fa6e27aa2df9c3d3bd75"),
    "tsd": Checkpoint("tsd", "Rhine-AI/basil-1b-tsd", "d7b35d413d3fcb9c174b7e52e7dcd61f161af283"),
})
REVISION = CHECKPOINTS["base"].revision  # Historical base benchmark metadata.

# These features and dimensions are built into the MLX kernels. The checkpoint
# can otherwise supply its own context limit, noise schedule parameters and weights.
_MLX_ARCHITECTURE = (
    "vocab_size", "dim", "n_layers", "n_heads", "cond_dim", "mlp_ratio",
    "adaLN", "block_size", "pad_token_id", "noise_schedule", "causal_x0",
    "causal_xt", "align_prompt_to_block", "loophole", "loop_layers",
    "loop_iter_conditioning", "loop_input_injection", "loop_state_init",
)
_SPECIAL_IDS = {"eos": 0, "pad": 1, "im_start": 2, "im_end": 3, "think": 4, "think_end": 5}


def validate_config(cfg):
    expected = BasilConfig()
    for field in _MLX_ARCHITECTURE:
        actual, required = getattr(cfg, field), getattr(expected, field)
        if actual != required or type(actual) is not type(required):
            raise ValueError(f"Unsupported MLX checkpoint config: {field}={actual!r}, expected {required!r}")
    if (type(cfg.max_seq_len) is not int or cfg.max_seq_len < cfg.block_size
            or cfg.max_seq_len % cfg.block_size):
        raise ValueError(f"Invalid MLX checkpoint max_seq_len: {cfg.max_seq_len!r}")
    if (type(cfg.loop_inference_loops) is not int or type(cfg.loop_train_max_loops) is not int
            or not 1 <= cfg.loop_inference_loops <= cfg.loop_train_max_loops):
        raise ValueError("Invalid MLX checkpoint loop counts")
    if type(cfg.noise_eps) not in (int, float) or not 0 < cfg.noise_eps < 1:
        raise ValueError(f"Invalid MLX checkpoint noise_eps: {cfg.noise_eps!r}")


def validate_weights(weights, model):
    expected = model.state_dict()
    missing = expected.keys() - weights.keys()
    extra = weights.keys() - expected.keys()
    if missing or extra:
        raise ValueError(f"MLX checkpoint tensor names differ: missing={sorted(missing)}, unexpected={sorted(extra)}")
    for name, tensor in expected.items():
        actual = weights[name]
        if actual.shape != tuple(tensor.shape):
            raise ValueError(f"MLX checkpoint tensor {name} has shape {actual.shape}, expected {tuple(tensor.shape)}")
        dtype = mx.float32 if name == "backbone.rotary_emb.inv_freq" else mx.bfloat16
        if actual.dtype != dtype:
            raise ValueError(f"MLX checkpoint tensor {name} has dtype {actual.dtype}, expected {dtype}")


def host(x):
    return torch.from_numpy(np.array(x))


class MLXEngine:
    native_latent = False

    def __init__(self, *, checkpoint="base"):
        try:
            self.checkpoint = CHECKPOINTS[checkpoint]
        except KeyError:
            raise ValueError(f"Unknown MLX checkpoint {checkpoint!r}; choose from {', '.join(CHECKPOINTS)}") from None

        spec = self.checkpoint
        try:
            self.checkpoint_path = Path(snapshot_download(
                spec.repo_id, revision=spec.revision,
                allow_patterns=["config.json", "model.safetensors", "tokenizer/*"],
            ))
        except (OSError, HfHubHTTPError) as exc:
            raise RuntimeError(f"Unable to resolve MLX checkpoint {spec.repo_id}@{spec.revision}: {exc}") from exc

        path = self.checkpoint_path
        cfg = BasilConfig.from_json(path / "config.json")
        validate_config(cfg)
        tokenizer = ChatTokenizer(path / "tokenizer", cfg.special_tokens)
        if tokenizer.vocab_size != cfg.vocab_size or tokenizer.ids != _SPECIAL_IDS:
            raise ValueError(
                f"MLX checkpoint tokenizer has vocab_size={tokenizer.vocab_size}, ids={tokenizer.ids}; "
                f"expected vocab_size={cfg.vocab_size}, ids={_SPECIAL_IDS}"
            )

        # Reuse prompt formatting, tensor shapes and schedule without allocating Torch weights.
        with torch.device("meta"):
            skeleton = BasilModel(cfg)
        self.inf = BasilInference(skeleton, tokenizer, device="cpu")
        self.device = self.inf.device  # Small sampler bookkeeping tensors live on CPU.
        self.B_sz = cfg.block_size
        self.hidden_size = cfg.dim
        self.buckets = (1, 4, 8, 12)
        self.max_seq = cfg.max_seq_len
        self.schedule, _ = skeleton.backbone._schedule(cfg.loop_inference_loops)
        mx.set_default_device(mx.gpu)
        weights = mx.load(str(path / "model.safetensors"))
        validate_weights(weights, skeleton)
        self.w = {name.removeprefix("backbone."): value for name, value in weights.items()}
        mx.eval(self.w)
        self.reset_cache()

    def reset_cache(self):
        self.cache_len = 0
        self.cache = [None] * len(self.schedule)

    def linear(self, name, x):
        result = x @ self.w[name + ".weight"].T
        bias = self.w.get(name + ".bias")
        return result if bias is None else result + bias

    def norm(self, name, x):
        return mx.fast.layer_norm(x, self.w[name + ".weight"], None, 1e-5)

    def attend(self, slot, q, k, v, write):
        batch = q.shape[0]
        if self.cache[slot] is not None:
            pk, pv = self.cache[slot]
            shape = (batch, *pk.shape[1:])
            k = mx.concatenate([mx.broadcast_to(pk, shape), k], axis=2)
            v = mx.concatenate([mx.broadcast_to(pv, shape), v], axis=2)
        if write:
            self.cache[slot] = (k, v)
        return mx.fast.scaled_dot_product_attention(q, k, v, scale=0.125)

    def conditioning(self, sigma, dtype):
        phase = sigma.astype(mx.float32) * mx.exp(-math.log(10000) * mx.arange(128) / 128)
        emb = mx.concatenate([mx.cos(phase), mx.sin(phase)], axis=-1).astype(dtype)
        return nn.silu(self.linear("sigma_map.mlp.2", nn.silu(self.linear("sigma_map.mlp.0", emb))))[:, None]

    def modulation(self, prefix, conditioning, chunks):
        return mx.split(self.linear(prefix + "adaLN_modulation", conditioning), chunks, axis=-1)

    def rotary(self, offset, length, dtype):
        freq = mx.arange(offset, offset + length)[:, None] * self.w["rotary_emb.inv_freq"].astype(mx.float32)
        cos, sin = mx.cos(freq).astype(dtype), mx.sin(freq).astype(dtype)

        def rotate(t):
            left, right = mx.split(t, 2, axis=-1)
            return mx.concatenate([left*cos - right*sin, right*cos + left*sin], axis=-1)

        return rotate

    def transform(self, slot, prefix, x, mods, rotate, write):
        shift, scale, gate, shift2, scale2, gate2 = mods
        z = self.norm(prefix + "norm1", x) * (1 + scale) + shift
        batch, length, dim = x.shape
        qkv = self.linear(prefix + "attn_qkv", z).reshape(batch, length, 3, 32, 64)
        q, k, v = [qkv[:, :, j].transpose(0, 2, 1, 3) for j in range(3)]
        q, k = rotate(q), rotate(k)
        z = self.attend(slot, q, k, v, write)
        x = x + gate * self.linear(prefix + "attn_out", z.transpose(0, 2, 1, 3).reshape(batch, length, dim))
        z = self.norm(prefix + "norm2", x) * (1 + scale2) + shift2
        z = nn.gelu_approx(self.linear(prefix + "mlp.0", z))
        x = x + gate2 * self.linear(prefix + "mlp.2", z)
        return x

    def backbone(self, tokens, offset, sigma, latent=None, write=False):
        x = self.w["tok_embeddings.embedding"][tokens]
        if latent is not None:
            x = x + self.norm("loophole_norm", latent)
        c = self.conditioning(sigma, x.dtype)
        rotate = self.rotary(offset, tokens.shape[1], x.dtype)
        mods = {}
        for slot, (layer, iteration) in enumerate(self.schedule):
            if layer == 2:
                if iteration == 0:
                    delta = nn.softplus(self.w["loop_write.gate"])
                    decay = mx.exp(-delta * mx.exp(self.w["loop_write.log_rate"]))
                    injection = delta * self.linear("loop_write.proj", x)
                    x = mx.random.normal(x.shape, dtype=x.dtype) / math.sqrt(self.hidden_size)
                x = decay * x + injection
            prefix = f"layers.{layer}."
            if layer not in mods:
                mods[layer] = self.modulation(prefix, c, 6)
            x = self.transform(slot, prefix, x, mods[layer], rotate, write)
        shift, scale = self.modulation("norm.", c, 2)
        return self.norm("norm.norm_final", x) * (1 + scale) + shift, x

    def extend_cache(self, x0, target_len):
        count = 0
        while self.cache_len < target_len:
            start = self.cache_len
            tokens = mx.array(x0[:, start:start+self.B_sz].numpy())
            self.backbone(tokens, start, mx.zeros((1, 1)), write=True)
            mx.eval(self.cache)
            self.cache_len += self.B_sz
            count += 1
        return count

    def reduce_logits(self, logits):
        logits = logits.astype(mx.float32)
        logp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
        probs = mx.exp(logp)
        return (mx.argmax(logits, axis=-1).astype(mx.int32), mx.max(probs, axis=-1),
                  -mx.sum(probs * logp, axis=-1))

    def forward_block(self, tokens, index, alpha, latent):
        sigma = -mx.log(mx.array(alpha.numpy())).astype(mx.bfloat16)
        prev = latent
        if latent is not None and not self.native_latent:
            prev = mx.array(latent.float().numpy()).astype(mx.bfloat16)
        out, next_latent = self.backbone(mx.array(tokens.numpy()), index*self.B_sz, sigma, prev)
        predictions = self.reduce_logits(self.linear("output", out))
        if self.native_latent:
            mx.eval(predictions, next_latent)
            return (*map(host, predictions), next_latent)
        result = (*predictions, next_latent.astype(mx.float32))
        mx.eval(result)
        return tuple(host(value) for value in result)


def make_engine(name, *, checkpoint="base"):
    """Load only the optional implementation requested on the command line."""
    if name == "scheduled":
        from scheduled_mlx import ScheduledEngine
        return ScheduledEngine(checkpoint=checkpoint)
    if name == "scheduled-deep":
        from scheduled_mlx import ScheduledDeepEngine
        return ScheduledDeepEngine(checkpoint=checkpoint)
    if name == "lookup":
        from deep_fused_mlx import DeepFusedEngine
        return DeepFusedEngine(checkpoint=checkpoint, grouped_modulation=False)
    if name == "deep":
        from deep_fused_mlx import DeepFusedEngine
        return DeepFusedEngine(checkpoint=checkpoint)
    if name == "fused8":
        from fused_int8_mlx import FusedInt8Engine
        return FusedInt8Engine(checkpoint=checkpoint)
    if name in ("packed4", "packed8"):
        from packed_mlx import PackedEngine
        return PackedEngine(int(name[-1]), checkpoint=checkpoint)
    if name in ("fused", "fused-adaln"):
        from fused_mlx import FusedEngine
        return FusedEngine(checkpoint=checkpoint, fuse_adaln=name == "fused-adaln")
    if name == "ane-prefill":
        from ane_prefill import AnePrefillEngine
        return AnePrefillEngine(checkpoint=checkpoint)
    if name in ("coreml", "ane-draft", "ane-prompt"):
        from coreml_basil import CoreMLEngine
        core = CoreMLEngine(checkpoint=checkpoint)
        if name == "coreml":
            return core
        from ane_draft import generate_ane_draft
        gpu = make_engine("fast", checkpoint=checkpoint)
        gpu.drafter = core
        gpu.gated_decoder = lambda engine, ids, **kw: generate_ane_draft(
            engine, core, ids, prompt_aware=name == "ane-prompt", **kw
        )
        return gpu
    if name == "fast":
        from fast_mlx import FastEngine
        return FastEngine(checkpoint=checkpoint)
    if name == "hybrid":
        from hybrid_mlx import HybridEngine
        return HybridEngine(checkpoint=checkpoint)
    if name in ("int4", "int8"):
        from quantized_mlx import QuantizedEngine
        return QuantizedEngine(int(name[-1]), checkpoint=checkpoint)
    if name == "shared":
        from shared_prefix import SharedPrefixEngine
        return SharedPrefixEngine(checkpoint=checkpoint)
    if name == "prefill":
        from parallel_prefill import ParallelPrefillEngine
        return ParallelPrefillEngine(checkpoint=checkpoint)
    if name != "baseline":
        raise ValueError(f"Unknown engine {name}")
    return MLXEngine(checkpoint=checkpoint)


def _validate_free_tuning(free_threshold, max_free):
    if free_threshold is not None and not 0.0 <= free_threshold <= 2.0:
        raise ValueError("--free-threshold must be between 0 and 2")
    if max_free is not None and (type(max_free) is not int or not 1 <= max_free <= 32):
        raise ValueError("--max-free must be an integer between 1 and 32")


def configure_gated(engine, *, draft_cap=None, adaptive=False, device_sampler=False,
                    free_threshold=None, max_free=None, swift_sampler=False, early_stop=False):
    """Configure one fresh engine. Adaptive state is created anew for each request."""
    if sum((draft_cap is not None, adaptive, device_sampler)) > 1:
        raise ValueError("select one draft or sampler option")
    free_tuning = free_threshold is not None or max_free is not None
    if swift_sampler and draft_cap != 1:
        raise ValueError("Swift sampling requires --draft-cap 1")
    if (free_tuning or swift_sampler or early_stop) and (adaptive or device_sampler):
        raise ValueError("these sampler options cannot be combined with adaptive drafting or device sampling")
    _validate_free_tuning(free_threshold, max_free)

    if draft_cap is not None:
        engine.buckets = (draft_cap + 1,)
    if adaptive:
        from inspect import signature
        from adaptive_draft import DraftPolicy
        from basil_infer import samplers
        if "draft_policy_factory" not in signature(samplers.generate_gated_orderfree).parameters:
            raise RuntimeError("Run python setup_basil.py to upgrade the pinned sampler")
        engine.gated_decoder = partial(samplers.generate_gated_orderfree, draft_policy_factory=DraftPolicy)
    elif device_sampler:
        from device_sampler import generate_device
        engine.gated_decoder = generate_device
    elif free_tuning or early_stop or swift_sampler:
        from basil_infer import samplers
        tuning = {}
        if free_threshold is not None:
            tuning.update(tau_free=free_threshold, gamma_free=free_threshold)
        if max_free is not None:
            tuning["max_free"] = max_free
        decoder = samplers.generate_gated_orderfree
        if swift_sampler:
            from swift_mlx import generate_swift
            decoder = generate_swift
        if early_stop:
            tuning["early_stop"] = True
        engine.gated_decoder = partial(decoder, **tuning)


def decode(engine, prompt, *, mode, think, max_new_tokens):
    decoder = getattr(engine, "gated_decoder", None)
    if decoder is None:
        return generate(engine, prompt, mode=mode, think=think, max_new_tokens=max_new_tokens)
    if mode != "gated_of":
        raise ValueError("custom sampling requires gated_of")
    from basil_infer.samplers import DECODE_PRESETS
    ids = engine.inf.build_prompt(prompt, max_new_tokens, think=think) if isinstance(prompt, str) else list(prompt)
    preset = DECODE_PRESETS[mode][1]
    if isinstance(decoder, partial):
        # Explicit call keywords would override the decoder's bound tuning.
        preset = {name: value for name, value in preset.items() if name not in decoder.keywords}
    tokens, stats = decoder(engine, ids, max_new_tokens=max_new_tokens, **preset)
    return engine.inf.decode(tokens, skip_special_tokens=False), stats


def main(argv=None):
    import json
    import sys
    from time import perf_counter

    from reasoning_text import extract_answer

    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="Stdin mode reads until EOF and emits one JSON response per nonblank line.",
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("prompt", nargs="?")
    source.add_argument("--stdin", action="store_true", help="Reuse the model for prompts on stdin")
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--engine", choices=("baseline", "fast", "int4", "int8", "shared", "prefill", "hybrid",
                                              "packed4", "packed8", "fused", "fused-adaln", "scheduled", "scheduled-deep", "lookup", "deep",
                                              "fused8", "coreml", "ane-prefill", "ane-draft", "ane-prompt"),
                        default="baseline")
    parser.add_argument("--checkpoint", choices=tuple(CHECKPOINTS), default="base",
                        help="Pinned checkpoint to load (default: base)")
    parser.add_argument("--mode", choices=("gated_of", "prefix_eb", "lossless"), default="gated_of")
    tuning = parser.add_mutually_exclusive_group()
    tuning.add_argument("--draft-cap", type=int, choices=(1, 2, 3, 5, 7, 11), default=None)
    tuning.add_argument("--adaptive-draft", action="store_true",
                        help="Adjust draft width within each gated request (fast or hybrid)")
    tuning.add_argument("--device-sampler", action="store_true",
                        help="Use GPU verification decisions (fast or hybrid, gated_of)")
    parser.add_argument("--swift-sampler", action="store_true",
                        help="Use the Swift gated decoder with --draft-cap 1")
    parser.add_argument("--early-stop", action="store_true",
                        help="Finish once all positions through a stop token are frozen")
    parser.add_argument("--free-threshold", type=float, metavar="FLOAT",
                        help="Set both free commit entropy thresholds from 0 to 2 (gated_of)")
    parser.add_argument("--max-free", type=int, metavar="INT",
                        help="Limit free commits per iteration from 1 to 32 (gated_of)")
    parser.add_argument("--think", action="store_true",
                        help="Generate a native reasoning block before the final answer")
    parser.add_argument("--seed", type=int, help="Reset the MLX and Torch seeds for each prompt")
    args = parser.parse_args(argv)
    if args.max_new_tokens < 1:
        parser.error("--max-new-tokens must be positive")
    if args.engine in ("coreml", "ane-prefill", "ane-draft", "ane-prompt") and args.mode != "gated_of":
        parser.error("Core ML experiments require gated_of")
    if args.draft_cap is not None and args.mode != "gated_of":
        parser.error("--draft-cap is specific to gated_of")
    if (args.adaptive_draft or args.device_sampler) and (
        args.engine not in ("fast", "hybrid") or args.mode != "gated_of"
    ):
        parser.error("adaptive drafting and device sampling require fast or hybrid with gated_of")
    if args.swift_sampler and args.draft_cap != 1:
        parser.error("--swift-sampler requires --draft-cap 1")
    if args.free_threshold is not None or args.max_free is not None or args.early_stop or args.swift_sampler:
        supported = ("fast", "packed4", "packed8", "fused", "fused-adaln", "scheduled", "scheduled-deep", "lookup", "deep", "fused8")
        if args.engine not in supported or args.mode != "gated_of":
            parser.error("these sampler options require gated_of with " + ", ".join(supported))
        if args.adaptive_draft or args.device_sampler:
            parser.error("these sampler options cannot be combined with adaptive drafting or device sampling")
        try:
            _validate_free_tuning(args.free_threshold, args.max_free)
        except ValueError as exc:
            parser.error(str(exc))
    if args.seed is not None and not 0 <= args.seed < 2**32:
        parser.error("--seed must be between 0 and 4294967295")

    prompts = (line.rstrip("\r\n") for line in sys.stdin if line.strip()) if args.stdin else (args.prompt,)
    engine = None
    for prompt in prompts:
        load_s = None
        if engine is None:
            started = perf_counter()
            engine = make_engine(args.engine, checkpoint=args.checkpoint)
            configure_gated(engine, draft_cap=args.draft_cap, adaptive=args.adaptive_draft,
                            device_sampler=args.device_sampler, free_threshold=args.free_threshold,
                            max_free=args.max_free, swift_sampler=args.swift_sampler, early_stop=args.early_stop)
            load_s = perf_counter() - started
        if args.seed is not None:
            mx.random.seed(args.seed)
            torch.manual_seed(args.seed)
        if args.engine == "coreml":
            inf = engine.inf
            prompt = inf.tokenizer.generation_prompt(inf.tokenizer.prompt_ids(prompt), args.think, inf.align_block)
            if len(prompt) + args.max_new_tokens > engine.max_seq:
                parser.error(f"Core ML prompt and output budget exceed {engine.max_seq} positions")
        # The gated sampler resets the engine's KV cache for each request.
        started = perf_counter()
        text, stats = decode(engine, prompt, mode=args.mode, think=args.think,
                             max_new_tokens=args.max_new_tokens)
        if args.stdin:
            result = {
                "text": text,
                "tokens": stats.tokens,
                "finish_reason": stats.finish_reason,
                "request_s": perf_counter() - started,
            }
            if args.think:
                result["final_answer"] = extract_answer(text, think=True)
            if load_s is not None:
                result["load_s"] = load_s
            print(json.dumps(result), flush=True)
        else:
            print(extract_answer(text, think=True) if args.think else text)
            print(f"{stats.tokens} tokens in {stats.elapsed_s:.2f}s")


if __name__ == "__main__":
    main()
