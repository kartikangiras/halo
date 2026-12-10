"""Stand-ins for llama.cpp's file tools, and a small GGUF and safetensors writer, for testing the laptop build
offline (tests/test_laptop.py).

As a script it is one of two tools, named by its first argument:

    fake_llama_tools.py llama-export-lora -m BASE --lora ADAPTER -o OUT -t N
    fake_llama_tools.py llama-quantize IN OUT TYPE [N]

llama-export-lora writes OUT as BASE with every weight the adapter covers replaced by base + alpha / rank x B.A as
16-bit floats, and prints the line the real tool ends with. llama-quantize copies IN to OUT. Environment switches
turn on the ways the real tools can go wrong: FAKE_NO_BF16=1 (export-lora refuses a base file not named
base-f16.gguf, as an older one refuses bfloat16), FAKE_EXPORT_FAIL=1, FAKE_EXPORT_HALF=1 (half the update),
FAKE_EXPORT_FEWER=1 (reports one merged weight fewer), FAKE_QUANTIZE_FAIL=1.

Writer stands in for gguf.GGUFWriter. It takes the calls lora_gguf.py makes and writes GGUF version 3 as the
format's specification describes it.
"""
import json
import os
import shutil
import struct
import sys

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
__import__("paths")  # ../paths.py puts every folder of the project on sys.path, for the import below
import lora_gguf as LG  # noqa: E402


def to_bf16(x):
    """float32 -> bfloat16 as uint16: the top half of each float32."""
    return (np.ascontiguousarray(x, dtype=np.float32).view(np.uint32) >> 16).astype(np.uint16)


def bf16(x):
    """float32 values cut to what bfloat16 holds."""
    return (to_bf16(x).astype(np.uint32) << 16).view(np.float32).reshape(np.shape(x))


def write_safetensors(path, tensors):
    """{name: float32 array} as a safetensors file with bfloat16 data: an 8-byte header size, a JSON header,
    then the raw numbers."""
    header, blobs, at = {"__metadata__": {"format": "pt"}}, [], 0
    for name, data in tensors.items():
        raw = to_bf16(data).tobytes()
        header[name] = {"dtype": "BF16", "shape": list(data.shape), "data_offsets": [at, at + len(raw)]}
        blobs.append(raw)
        at += len(raw)
    head = json.dumps(header).encode()
    head += b" " * (-len(head) % 8)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(head)) + head + b"".join(blobs))


class Writer:
    """The calls lora_gguf.py makes on gguf.GGUFWriter. add_tensor also takes bfloat16 as a uint16 array with
    raw_dtype=LG.BF16, and add_array an array of one of GGUF's value types."""

    def __init__(self, path, arch):
        self.path, self.pairs, self.tensors = path, [("general.architecture", LG.STRING, arch)], []

    def add_string(self, key, value):
        self.pairs.append((key, LG.STRING, value))

    def add_float32(self, key, value):
        self.pairs.append((key, 6, value))

    def add_uint32(self, key, value):
        self.pairs.append((key, 4, value))

    def add_array(self, key, item, values):
        self.pairs.append((key, LG.ARRAY, (item, values)))

    def add_tensor(self, name, data, raw_dtype=None):
        kind = raw_dtype if raw_dtype is not None else {"float32": LG.F32, "float16": LG.F16}[str(data.dtype)]
        self.tensors.append((name, np.ascontiguousarray(data), kind))

    def write_header_to_file(self):
        pass

    def write_kv_data_to_file(self):
        pass

    def write_tensors_to_file(self):
        pass

    @staticmethod
    def text(s):
        raw = s.encode()
        return struct.pack("<Q", len(raw)) + raw

    def value(self, kind, v):
        if kind == LG.STRING:
            return self.text(v)
        if kind == LG.ARRAY:
            return struct.pack("<IQ", v[0], len(v[1])) + b"".join(self.value(v[0], x) for x in v[1])
        return struct.pack(LG.SCALARS[kind], v)

    def close(self):
        head = b"GGUF" + struct.pack("<IQQ", 3, len(self.tensors), len(self.pairs))
        for key, kind, v in self.pairs:
            head += self.text(key) + struct.pack("<I", kind) + self.value(kind, v)
        blobs, at = [], 0
        for name, data, kind in self.tensors:
            raw = data.tobytes()
            head += self.text(name) + struct.pack("<I", data.ndim)
            head += b"".join(struct.pack("<Q", n) for n in reversed(data.shape)) + struct.pack("<IQ", kind, at)
            raw += b"\0" * (-len(raw) % 32)
            blobs.append(raw)
            at += len(raw)
        with open(self.path, "wb") as f:
            f.write(head + b"\0" * (-len(head) % 32) + b"".join(blobs))


def option(argv, flag):
    return argv[argv.index(flag) + 1] if flag in argv else None


def export_lora(argv):
    if "--help" in argv:
        print("example usage:\n\n  llama-export-lora -m base-model.gguf --lora lora-file.gguf -o merged-f16.gguf")
        return 0
    base, adapter, out = option(argv, "-m"), option(argv, "--lora"), option(argv, "-o")
    if os.environ.get("FAKE_EXPORT_FAIL") == "1":
        print("failed to load input GGUF from " + str(base))
        return 1
    if os.environ.get("FAKE_NO_BF16") == "1" and not base.endswith("base-f16.gguf"):
        print("unsupported quantization type bf16")
        return 1
    (pairs, lora), (base_pairs, tensors) = LG.gguf_index(adapter), LG.gguf_index(base)
    scale = 0.5 if os.environ.get("FAKE_EXPORT_HALF") == "1" else 1.0
    merged, n = Writer(out, base_pairs["general.architecture"]), 0
    for name, info in tensors.items():
        data = LG.gguf_tensor(base, info, name)
        if name + ".lora_a" in lora:
            a, b = (LG.gguf_tensor(adapter, lora[name + s]).astype(np.float64) for s in (".lora_a", ".lora_b"))
            update = scale * pairs["adapter.lora.alpha"] / a.shape[0] * (b @ a)
            merged.add_tensor(name, (data.astype(np.float64) + update).astype(np.float16))
            n += 1
        elif info["type"] == LG.BF16:
            merged.add_tensor(name, to_bf16(data), LG.BF16)
        else:
            merged.add_tensor(name, data)
    merged.close()
    n -= os.environ.get("FAKE_EXPORT_FEWER") == "1"
    print(f"run_merge : merged {n} tensors with lora adapters\nrun_merge : wrote {len(tensors)} tensors to output "
          f"file\ndone, output file is {out}")
    return 0


def quantize(argv):
    if "--help" in argv or len(argv) < 3:
        print("usage: llama-quantize [--help] model-f32.gguf [model-quant.gguf] type [nthreads]")
        return 1
    if os.environ.get("FAKE_QUANTIZE_FAIL") == "1":
        print("llama_model_quantize: failed to quantize: unknown model architecture")
        return 1
    shutil.copyfile(argv[0], argv[1])
    print(f"main: quantize time = 1.00 ms ({argv[2]})")
    return 0


if __name__ == "__main__":
    sys.exit({"llama-export-lora": export_lora, "llama-quantize": quantize}[sys.argv[1]](sys.argv[2:]))
