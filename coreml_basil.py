"""Single-row Core ML inference for Basil-1B, with the existing Torch samplers."""

from __future__ import annotations

import fcntl
import math
import os
import platform
from collections import Counter
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from huggingface_hub import snapshot_download
from safetensors import safe_open

from basil_infer.formatting import ChatTokenizer
from basil_infer.model import BasilConfig, BasilInference, BasilModel
from basil_mlx import CHECKPOINTS, _SPECIAL_IDS, validate_config

_MODEL_FORMAT = 2


class CoreMLEngine:
    """Run model projections, attention and recurrent updates in Core ML.

    The fixed-size models accept a 32-token row and a bounded clean prefix.
    Verification batches run one row at a time and share that prefix. Torch
    handles the sampler and logit reductions. NumPy holds the clean KV cache.
    """

    native_latent = False
    latent_dtype = torch.float32
    buckets = (1, 4, 8, 12)

    def __init__(self, *, checkpoint="base", cache_dir=None, compute_units="CPU_AND_NE", prefix_capacity=256):
        if platform.system() != "Darwin" or platform.machine() != "arm64":
            raise RuntimeError("Core ML Basil requires macOS on Apple silicon")
        if tuple(map(int, platform.mac_ver()[0].split(".")[:2])) < (15, 0):
            raise RuntimeError("Core ML Basil requires macOS 15 or later")
        try:
            import coremltools as ct
        except ImportError as exc:
            raise RuntimeError("Install coremltools 9 to run Core ML Basil") from exc

        if compute_units not in ("CPU_AND_NE", "CPU_ONLY"):
            raise ValueError("Core ML Basil accepts CPU_AND_NE or CPU_ONLY")
        self.compute_units = compute_units
        self._ct = ct
        self._compute_unit = ct.ComputeUnit[compute_units]
        try:
            self.checkpoint = CHECKPOINTS[checkpoint]
        except KeyError:
            raise ValueError(f"Unknown Core ML checkpoint {checkpoint!r}; choose from {', '.join(CHECKPOINTS)}") from None

        spec = self.checkpoint
        self.checkpoint_path = Path(snapshot_download(
            spec.repo_id,
            revision=spec.revision,
            allow_patterns=["config.json", "model.safetensors", "tokenizer/*"],
        ))
        self._weights_path = self.checkpoint_path / "model.safetensors"
        self.config = BasilConfig.from_json(self.checkpoint_path / "config.json")
        validate_config(self.config)
        cfg = self.config
        self.B_sz = cfg.block_size
        self.hidden_size = cfg.dim
        self._head_dim = cfg.dim // cfg.n_heads
        if (type(prefix_capacity) is not int or prefix_capacity < self.B_sz
                or prefix_capacity % self.B_sz or prefix_capacity > cfg.max_seq_len - self.B_sz):
            raise ValueError("prefix_capacity must be a whole number of blocks and leave room for one decode block")
        self.prefix_capacity = prefix_capacity
        self.max_seq = prefix_capacity + self.B_sz
        self._kv_shape = (1, cfg.n_heads, prefix_capacity, self._head_dim)
        self._hidden_shape = (1, self.B_sz, cfg.dim)

        tokenizer = ChatTokenizer(self.checkpoint_path / "tokenizer", cfg.special_tokens)
        if tokenizer.vocab_size != cfg.vocab_size or tokenizer.ids != _SPECIAL_IDS:
            raise ValueError("Core ML checkpoint tokenizer differs from the pinned model")
        with torch.device("meta"):
            skeleton = BasilModel(replace(cfg, max_seq_len=self.max_seq))
        self.inf = BasilInference(skeleton, tokenizer, device="cpu")
        self.device = self.inf.device
        self.schedule, _ = skeleton.backbone._schedule(cfg.loop_inference_loops)
        expected = skeleton.state_dict()
        with safe_open(self._weights_path, framework="pt", device="cpu") as weights:
            if set(weights.keys()) != expected.keys():
                raise ValueError("Core ML checkpoint tensor names differ from the Basil architecture")
            for name, tensor in expected.items():
                weight = weights.get_slice(name)
                dtype = "F32" if name == "backbone.rotary_emb.inv_freq" else "BF16"
                if tuple(weight.get_shape()) != tuple(tensor.shape) or weight.get_dtype() != dtype:
                    raise ValueError(f"Invalid Core ML checkpoint tensor {name}")
            self._inv_freq = weights.get_tensor("backbone.rotary_emb.inv_freq").numpy().copy()

        self._freqs = np.exp(-math.log(10000) * np.arange(128, dtype=np.float32) / 128)
        if cache_dir is None:
            cache_dir = os.environ.get("BASIL_COREML_CACHE_DIR") or Path.home() / "Library" / "Caches" / "basil-coreml"
        version = f"{platform.mac_ver()[0]}-coremltools{ct.__version__}-v{_MODEL_FORMAT}"
        self.cache_dir = Path(cache_dir).expanduser().resolve() / spec.revision / version
        self._models = {}
        self._empty_kv = np.zeros(self._kv_shape, dtype=np.float16)
        self._empty_latent = np.zeros(self._hidden_shape, dtype=np.float16)
        self.reset_cache()

    def _component_path(self, component):
        if isinstance(component, int):
            return self.cache_dir / f"layer-{component:02d}-prefix-{self.prefix_capacity}.mlmodelc"
        return self.cache_dir / f"{component}.mlmodelc"

    def _compile(self, component):
        path = self._component_path(component)
        if path.is_dir():
            return path
        path.parent.mkdir(parents=True, exist_ok=True)
        # Different processes may build or benchmark the same pinned checkpoint.
        with path.with_suffix(".lock").open("a+b") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if not path.is_dir():
                from coreml_graphs import layer_program, output_program, recurrence_program, stem_program

                with safe_open(self._weights_path, framework="pt", device="cpu") as weights:
                    def weight(name):
                        return weights.get_tensor("backbone." + name).to(dtype=torch.float16).numpy()

                    if isinstance(component, int):
                        program = layer_program(self.config, weight, component, self.prefix_capacity)
                    else:
                        builder = {"stem": stem_program, "recurrence": recurrence_program, "output": output_program}
                        program = builder[component](self.config, weight)

                with TemporaryDirectory(dir=path.parent) as tmp:
                    package = str(Path(tmp) / "model.mlpackage")
                    compiled = str(Path(tmp) / "model.mlmodelc")
                    model = self._ct.convert(
                        program,
                        convert_to="mlprogram",
                        minimum_deployment_target=self._ct.target.macOS15,
                        skip_model_load=True,
                    )
                    model.save(package)
                    self._ct.models.utils.compile_model(package, compiled)
                    os.replace(compiled, path)
        return path

    def _model(self, component):
        if component not in self._models:
            from coreml_native import NativeModel

            path = self._compile(component)
            if isinstance(component, int):
                kv = (1, self.config.n_heads, self.B_sz, self._head_dim)
                outputs = {"output_hidden": self._hidden_shape, "key": kv, "value": kv}
            elif component == "stem":
                outputs = {"hidden": self._hidden_shape, "conditioning": (1, 1, self.config.cond_dim)}
            elif component == "recurrence":
                outputs = {"injection": self._hidden_shape, "loop_state": self._hidden_shape}
            else:
                outputs = {"logits": (1, self.B_sz, self.config.vocab_size)}
            self._models[component] = NativeModel(
                path, cache_dir=self.cache_dir.parent.parent, compute_units=self.compute_units, output_shapes=outputs,
            )
        return self._models[component]

    def _components(self, *, include_output=True):
        components = ("stem", "recurrence", *range(self.config.n_layers))
        return (*components, "output") if include_output else components

    def prepare(self, *, include_output=True):
        """Compile and load the fixed-shape models before measuring inference."""
        for component in self._components(include_output=include_output):
            self._model(component)

    def placement_report(self, *, include_output=True):
        """Return preferred placements from MLComputePlan for this configuration."""
        from coremltools.models.compute_device import MLCPUComputeDevice, MLGPUComputeDevice, MLNeuralEngineComputeDevice
        from coremltools.models.compute_plan import MLComputePlan

        def device_name(device):
            if isinstance(device, MLNeuralEngineComputeDevice):
                return "ANE"
            if isinstance(device, MLCPUComputeDevice):
                return "CPU"
            if isinstance(device, MLGPUComputeDevice):
                return "GPU"
            return "unknown"

        models = {}
        for component in self._components(include_output=include_output):
            path = self._compile(component)
            plan = MLComputePlan.load_from_path(str(path), compute_units=self._compute_unit)
            program = plan.model_structure.program
            counts = Counter()
            operations = []
            for op in program.functions["main"].block.operations:
                if op.operator_name == "const" or op.operator_name.startswith("constexpr_"):
                    continue
                usage = plan.get_compute_device_usage_for_mlprogram_operation(op)
                cost = plan.get_estimated_cost_for_mlprogram_operation(op)
                preferred = device_name(usage.preferred_compute_device) if usage else "unknown"
                supported = [device_name(device) for device in usage.supported_compute_devices] if usage else []
                counts[preferred] += 1
                operations.append({
                    "operator": op.operator_name,
                    "outputs": [output.name for output in op.outputs],
                    "preferred": preferred,
                    "supported": supported,
                    "estimated_cost": cost.weight if cost else None,
                })
            models[path.stem] = {"preferred_ops": dict(counts), "operations": operations}
        return {
            "compute_units": self.compute_units,
            "prefix_capacity": self.prefix_capacity,
            "models": models,
        }

    def reset_cache(self):
        self.cache_len = 0
        self._cache = None

    @property
    def cache(self):
        if self._cache is None:
            return [None] * len(self.schedule)
        return [(k[:, :, :self.cache_len, :], v[:, :, :self.cache_len, :]) for k, v in self._cache]

    def _allocate_cache(self):
        return [(np.zeros_like(self._empty_kv), np.zeros_like(self._empty_kv)) for _ in self.schedule]

    def load_cache(self, cache):
        """Copy clean-prefix K and V into this engine's fixed-size buffers."""
        if cache is None:
            self.reset_cache()
            return
        if len(cache) != len(self.schedule):
            raise ValueError("Core ML KV cache must have one entry per scheduled layer")
        if all(entry is None for entry in cache):
            self.reset_cache()
            return
        if any(entry is None or len(entry) != 2 for entry in cache):
            raise ValueError("Core ML KV cache must have a key and value in every slot")
        pairs = [tuple(np.asarray(array) for array in entry) for entry in cache]
        first = pairs[0][0]
        length = first.shape[2] if first.ndim == 4 else -1
        shape = (1, self.config.n_heads, length, self._head_dim)
        if length < 0 or length > self.prefix_capacity or length % self.B_sz:
            raise ValueError("Core ML KV cache length must fit the prefix capacity and be block-aligned")
        if any(array.shape != shape or array.dtype != np.float16 for pair in pairs for array in pair):
            raise ValueError(f"Core ML KV arrays must have shape {shape} and dtype float16")
        if not length:
            self.reset_cache()
            return
        buffers = self._allocate_cache()
        for (k_dst, v_dst), (k, v) in zip(buffers, pairs):
            k_dst[:, :, :length, :] = k
            v_dst[:, :, :length, :] = v
        self._cache = buffers
        self.cache_len = length

    def sample_recurrent_noise(self, shape, *, generator=None):
        """Draw the unscaled recurrent noise. Called once per model row."""
        return torch.randn(shape, device="cpu", dtype=torch.float32, generator=generator).numpy().astype(np.float16)

    def _run_row(self, tokens, offset, sigma, latent, *, collect_kv=False, generator=None):
        positions = np.arange(offset, offset + self.B_sz, dtype=np.float32)
        phases = positions[:, None] * self._inv_freq
        cos = np.cos(phases)[None, None].astype(np.float16)
        sin = np.sin(phases)[None, None].astype(np.float16)
        sigma_phases = np.float32(sigma) * self._freqs
        features = np.concatenate((np.cos(sigma_phases), np.sin(sigma_phases)))[None, None].astype(np.float16)
        mask = np.zeros((1, 1, 1, self.max_seq), dtype=np.float16)
        mask[..., self.cache_len:self.prefix_capacity] = -np.inf
        stem = self._model("stem").predict({
            "tokens": tokens,
            "latent": self._empty_latent if latent is None else latent,
            "sigma_features": features,
        })
        x, conditioning = stem["hidden"], stem["conditioning"]
        kv = []
        common = {"conditioning": conditioning, "cos": cos, "sin": sin, "mask": mask}
        first = self.config.loop_layers[0]
        injection = None
        for slot, (layer, iteration) in enumerate(self.schedule):
            inputs = common.copy()
            if layer == first:
                if iteration == 0:
                    noise_args = {} if generator is None else {"generator": generator}
                    noise = self.sample_recurrent_noise(self._hidden_shape, **noise_args)
                    recurrence = self._model("recurrence").predict({"prelude": x, "noise": noise})
                    x, injection = recurrence["loop_state"], recurrence["injection"]
                inputs["injection"] = injection
            prefix_k, prefix_v = (self._empty_kv, self._empty_kv) if self._cache is None else self._cache[slot]
            inputs.update(hidden=x, prefix_k=prefix_k, prefix_v=prefix_v)
            result = self._model(layer).predict(inputs)
            x = result["output_hidden"]
            if collect_kv:
                kv.append((result["key"], result["value"]))
        return x, conditioning, kv

    def extend_cache(self, x0, target_len):
        """Append clean blocks and return the number of forward passes."""
        if (target_len < self.cache_len or target_len > self.prefix_capacity or target_len % self.B_sz
                or x0.ndim != 2 or x0.shape[0] != 1 or x0.shape[1] < target_len):
            raise ValueError("Core ML prefill requires complete clean blocks within its prefix capacity")

        count = 0
        while self.cache_len < target_len:
            start = self.cache_len
            end = start + self.B_sz
            tokens = self._tokens(x0[:, start:end])
            _, _, kv = self._run_row(tokens, start, 0.0, None, collect_kv=True)
            if self._cache is None:
                self._cache = self._allocate_cache()
            for (cached_k, cached_v), (k, v) in zip(self._cache, kv):
                cached_k[:, :, start:end, :] = k
                cached_v[:, :, start:end, :] = v
            self.cache_len = end
            count += 1
        return count

    def _tokens(self, tokens):
        if (tokens.ndim != 2 or tokens.shape[0] == 0 or tokens.shape[1] != self.B_sz
                or tokens.is_floating_point() or tokens.is_complex() or tokens.dtype == torch.bool):
            raise ValueError(f"Core ML requires integer token rows of length {self.B_sz}")
        if (tokens < 0).any() or (tokens >= self.config.vocab_size).any():
            raise ValueError("Core ML token ID lies outside the Basil vocabulary")
        return tokens.detach().to(device="cpu", dtype=torch.int32).contiguous().numpy()

    def forward_logits(self, tokens, index, alpha, latent=None, *, allow_partial_prefix=False, generator=None):
        """Return the full logit tensor and the next Torch latent for a block."""
        offset = index * self.B_sz
        if (offset < 0 or offset >= self.max_seq or self.cache_len > offset
                or (self.cache_len != offset and not allow_partial_prefix)):
            raise ValueError(f"Core ML cache holds {self.cache_len} clean tokens for block {index}")

        tokens = self._tokens(tokens)
        rows = len(tokens)
        alpha = torch.as_tensor(alpha, dtype=torch.float32, device="cpu").reshape(-1)
        if alpha.numel() not in (1, rows) or not torch.all(torch.isfinite(alpha) & (alpha > 0)):
            raise ValueError("Core ML requires one positive finite alpha or one per row")
        sigmas = (-alpha.log()).expand(rows).tolist()
        if latent is not None:
            if (latent.ndim != 3 or tuple(latent.shape[1:]) != self._hidden_shape[1:]
                    or latent.shape[0] not in (1, rows)):
                raise ValueError("Core ML requires one latent block or one per token row")
            latent = latent.detach().to(device="cpu", dtype=torch.float16).expand(rows, -1, -1).contiguous().numpy()

        logits = np.empty((rows, self.B_sz, self.config.vocab_size), dtype=np.float32)
        next_latent = np.empty((rows, self.B_sz, self.hidden_size), dtype=np.float32)
        for i, sigma in enumerate(sigmas):
            previous = None if latent is None else latent[i:i + 1]
            hidden, conditioning, _ = self._run_row(
                tokens[i:i + 1], offset, sigma, previous, generator=generator,
            )
            output = self._model("output").predict({"hidden": hidden, "conditioning": conditioning})
            logits[i] = output["logits"][0]
            next_latent[i] = hidden[0]
        return torch.from_numpy(logits), torch.from_numpy(next_latent)

    def forward_block(self, tokens, index, alpha, latent):
        logits, next_latent = self.forward_logits(tokens, index, alpha, latent)
        logp = logits.log_softmax(dim=-1)
        probs = logp.exp()
        drawn = logits.argmax(dim=-1)
        confidence = probs.gather(-1, drawn.unsqueeze(-1)).squeeze(-1)
        entropy = -(probs * logp).sum(dim=-1)
        return drawn.to(torch.int32), confidence, entropy, next_latent
