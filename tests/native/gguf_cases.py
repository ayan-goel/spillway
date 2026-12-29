"""Tiny binary fixtures keep malformed-file tests independent of model downloads."""

from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest


INSPECT = sys.argv.pop(1)


def string(value):
    return struct.pack("<Q", len(value)) + value


def tensor(name=b"test", shape=(32, 2), kind=8, offset=0):
    return (string(name) + struct.pack("<I", len(shape))
            + struct.pack("<" + "Q"*len(shape), *shape) + struct.pack("<IQ", kind, offset))


def model(*entries, data=68, alignment=32):
    meta = (string(b"general.architecture") + struct.pack("<I", 8) + string(b"qwen3")
            + string(b"general.alignment") + struct.pack("<II", 4, alignment))
    header = struct.pack("<4sIQQ", b"GGUF", 3, len(entries), 2) + meta + b"".join(entries)
    return header + bytes(-len(header) % max(alignment, 1)) + bytes(data)


class IndexTests(unittest.TestCase):
    def run_file(self, raw):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "model.gguf"
            path.write_bytes(raw)
            return subprocess.run([INSPECT, str(path)], text=True, capture_output=True, timeout=5)

    def test_valid(self):
        result = self.run_file(model(tensor(), alignment=64))
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("qwen3 1 68", result.stdout)
        self.assertIn("test 8 32x2", result.stdout)

    def test_malformed(self):
        valid = model(tensor())
        cases = [b"", b"abcd" + valid[4:], valid[:4] + struct.pack("<I", 2) + valid[8:],
                 valid[:26], valid[:-1], model(tensor(shape=())), model(tensor(shape=(0, 2))),
                 model(tensor(shape=(31,))), model(tensor(shape=(32, 2**63))),
                 model(tensor(offset=2**64-32)), model(tensor(offset=1), data=128),
                 model(tensor(kind=999)), model(tensor(), alignment=3),
                 model(tensor(), tensor(offset=96), data=164),
                 model(tensor(), tensor(name=b"overlap", offset=32), data=128)]
        for i, case in enumerate(cases):
            with self.subTest(case=i):
                result = self.run_file(case)
                self.assertEqual(result.returncode, 1, result.stderr)
                self.assertTrue(result.stderr)


if __name__ == "__main__":
    unittest.main()
