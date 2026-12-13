"""ctypes adapter for native Core ML predictions with independent input storage."""

from __future__ import annotations

import ctypes
import hashlib
import os
import subprocess
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory
from weakref import finalize

import numpy as np

_MAX_RANK = 4
_DTYPES = {np.dtype("int32"): 1, np.dtype("float16"): 2, np.dtype("float32"): 3}
_ERROR_CAPACITY = 4096


class _Tensor(ctypes.Structure):
    _fields_ = [
        ("name", ctypes.c_char_p),
        ("data", ctypes.c_void_p),
        ("size", ctypes.c_size_t),
        ("rank", ctypes.c_int32),
        ("dtype", ctypes.c_int32),
        ("shape", ctypes.c_int64 * _MAX_RANK),
    ]


def _tensors(arrays):
    tensors = []
    for name, array in arrays.items():
        if not 1 <= array.ndim <= _MAX_RANK or not array.flags.c_contiguous or array.dtype not in _DTYPES:
            raise ValueError(f"Unsupported Core ML array layout for {name}")
        tensors.append(_Tensor(
            name.encode("utf-8"), array.ctypes.data, array.nbytes, array.ndim, _DTYPES[array.dtype],
            (ctypes.c_int64 * _MAX_RANK)(*array.shape),
        ))
    return (_Tensor * len(tensors))(*tensors)


@lru_cache
def _library(cache_dir):
    source = Path(__file__).with_suffix(".m")
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    target = cache_dir / f"coreml-native-{digest[:16]}.dylib"
    if not target.is_file():
        cache_dir.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=cache_dir) as tmp:
            library = Path(tmp) / target.name
            result = subprocess.run(
                [
                    "xcrun", "--sdk", "macosx", "clang", "-O2", "-fobjc-arc", "-dynamiclib",
                    "-mmacosx-version-min=15.0", "-framework", "CoreML", "-framework", "Foundation",
                    "-o", str(library), str(source),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            if result.returncode:
                raise RuntimeError(f"Failed to compile the native Basil Core ML binding: {result.stderr.strip()}")
            os.replace(library, target)

    lib = ctypes.CDLL(str(target))
    lib.basil_coreml_open.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_size_t]
    lib.basil_coreml_open.restype = ctypes.c_void_p
    lib.basil_coreml_close.argtypes = [ctypes.c_void_p]
    lib.basil_coreml_close.restype = None
    lib.basil_coreml_predict.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(_Tensor), ctypes.c_size_t,
        ctypes.POINTER(_Tensor), ctypes.c_size_t, ctypes.c_char_p, ctypes.c_size_t,
    ]
    lib.basil_coreml_predict.restype = ctypes.c_int
    return lib


class NativeModel:
    def __init__(self, path, *, cache_dir, compute_units, output_shapes):
        self._lib = _library(cache_dir)
        self._output_shapes = output_shapes
        self._name = path.name
        error = ctypes.create_string_buffer(_ERROR_CAPACITY)
        self._handle = self._lib.basil_coreml_open(
            os.fsencode(path), compute_units == "CPU_ONLY", error, len(error),
        )
        if not self._handle:
            raise RuntimeError(f"Failed to load Core ML model {self._name}: {error.value.decode('utf-8', 'replace')}")
        finalize(self, self._lib.basil_coreml_close, self._handle)

    def predict(self, inputs):
        inputs = {name: np.ascontiguousarray(array) for name, array in inputs.items()}
        outputs = {name: np.empty(shape, dtype=np.float16) for name, shape in self._output_shapes.items()}
        input_tensors = _tensors(inputs)
        output_tensors = _tensors(outputs)
        error = ctypes.create_string_buffer(_ERROR_CAPACITY)
        status = self._lib.basil_coreml_predict(
            self._handle, input_tensors, len(input_tensors), output_tensors, len(output_tensors), error, len(error),
        )
        if not status:
            raise RuntimeError(f"Core ML prediction failed in {self._name}: {error.value.decode('utf-8', 'replace')}")
        return outputs
