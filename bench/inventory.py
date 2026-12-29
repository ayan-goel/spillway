"""Inspect the pinned reference checkpoint with llama.cpp's metadata-only API."""

import ctypes as c
import json
from pathlib import Path

from .reference import MODELS


class InitParams(c.Structure):
    # This ABI matches ggml/include/gguf.h at b13791. Recheck it on upgrades.
    _fields_ = [("no_alloc", c.c_bool), ("ctx", c.POINTER(c.c_void_p))]


def tensors(path):
    lib = c.CDLL(".local/llama/libggml-base.dylib")

    def bind(name, result, *args):
        fn = getattr(lib, "gguf_" + name)
        fn.argtypes, fn.restype = args, result
        return fn

    open_file = bind("init_from_file", c.c_void_p, c.c_char_p, InitParams)
    release = bind("free", None, c.c_void_p)
    count = bind("get_n_tensors", c.c_int64, c.c_void_p)
    name = bind("get_tensor_name", c.c_char_p, c.c_void_p, c.c_int64)
    dims = bind("get_tensor_ne", c.POINTER(c.c_int64), c.c_void_p, c.c_int64)
    size = bind("get_tensor_size", c.c_size_t, c.c_void_p, c.c_int64)

    # A null tensor context avoids reading the 22 GB data section into memory.
    ctx = open_file(bytes(path), InitParams(True, None))
    if not ctx:
        raise ValueError("Failed to read GGUF metadata")
    try:
        return [(name(ctx, i).decode(), tuple(dims(ctx, i)[:4]), size(ctx, i))
                for i in range(count(ctx))]
    finally:
        release(ctx)


def routed_bytes(rows):
    # Only the 40 main layers participate in ordinary decode. Exclude draft heads.
    expected = {f"blk.{layer}.ffn_{part}_exps.weight"
                for layer in range(40) for part in ("gate", "up", "down")}
    found = set()
    total = 0
    for name, dims, size in rows:
        if name not in expected:
            continue
        # Equal byte strides are required for a route-independent traffic estimate.
        if name in found or dims[2:] != (256, 1) or size <= 0 or size % 256:
            raise ValueError(f"Invalid expert layout: {name}")
        total += size
        found.add(name)
    if found != expected:
        raise ValueError(f"Missing projections: {sorted(expected - found)[:3]}")
    return total


if __name__ == "__main__":
    model, length, _ = MODELS["qwen"]
    path = Path(".local/models") / model
    if path.stat().st_size != length:
        raise ValueError("Incomplete reference checkpoint")
    rows = tensors(path)
    routed = routed_bytes(rows)
    print(json.dumps({"tensors": len(rows), "routed_bytes": routed,
                      "other_tensor_bytes": sum(size for _, _, size in rows) - routed,
                      "routed_bytes_per_token": (routed // 256) * 8}, indent=2))
