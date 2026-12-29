"""Compare the native tensor directory to b13791 without loading weights."""

import ctypes as c
from pathlib import Path
import subprocess

from .inventory import InitParams
from .reference import MODELS


def check(path):
    library = c.CDLL(".local/llama/libggml-base.dylib")

    def bind(name, result, *args):
        fn = getattr(library, "gguf_" + name)
        fn.argtypes, fn.restype = args, result
        return fn

    ctx = bind("init_from_file", c.c_void_p, c.c_char_p, InitParams)(bytes(path), InitParams(True, None))
    if not ctx:
        raise ValueError("Reference rejected file")
    try:
        types = c.c_void_p, c.c_int64
        name = bind("get_tensor_name", c.c_char_p, *types)
        dims = bind("get_tensor_ne", c.POINTER(c.c_int64), *types)
        kind = bind("get_tensor_type", c.c_int, *types)
        offset = bind("get_tensor_offset", c.c_size_t, *types)
        size = bind("get_tensor_size", c.c_size_t, *types)
        start = bind("get_data_offset", c.c_size_t, c.c_void_p)(ctx)
        count = bind("get_n_tensors", c.c_int64, c.c_void_p)(ctx)
        expected = {name(ctx, i).decode(): (kind(ctx, i), tuple(dims(ctx, i)[:4]),
                    start + offset(ctx, i), size(ctx, i)) for i in range(count)}
    finally:
        bind("free", None, c.c_void_p)(ctx)

    output = subprocess.check_output(["build/spillway-inspect", path], text=True)
    header, *rows = output.splitlines()
    if len(rows) != count:
        raise ValueError("Directory length mismatch")
    for row in rows:
        key, t, axes, pos, length = row.split()
        shape = tuple(map(int, axes.split("x")))
        # gguf_get_tensor_ne pads missing outer dimensions to four with ones.
        actual = int(t), shape + (1,) * (4 - len(shape)), int(pos), int(length)
        if actual != expected.pop(key):
            raise ValueError(f"Reference mismatch for {key}")
    print(header, "matched")


if __name__ == "__main__":
    for name, _, _ in MODELS.values():
        check(Path(".local/models") / name)
