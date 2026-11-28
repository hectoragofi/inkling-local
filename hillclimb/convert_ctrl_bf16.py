"""Convert ONLY loop_*_ctrl_* F32 tensors to BF16 in a mainline Inkling 2 GGUF.
All metadata and all other tensors are copied byte-for-byte identically.
Usage: python -I convert_ctrl_bf16.py IN.gguf OUT.gguf
"""
import os
import struct
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gdump import rd, rstr, rval

GGML_TYPE_F32 = 0
GGML_TYPE_BF16 = 30


def f32_to_bf16_rte(arr: np.ndarray) -> np.ndarray:
    u32 = arr.view(np.uint32)
    is_nan = (u32 & 0x7FFFFFFF) > 0x7F800000
    rounding_bias = 0x00007FFF + ((u32 >> 16) & 1)
    rounded = u32 + rounding_bias
    bf16 = (rounded >> 16).astype(np.uint16)
    if np.any(is_nan):
        bf16[is_nan] = ((u32[is_nan] >> 16) | 0x0040).astype(np.uint16)
    return bf16


def parse(path: str):
    with open(path, "rb") as f:
        assert f.read(4) == b"GGUF"
        ver = rd(f, "I")
        nt, nkv = rd(f, "Q"), rd(f, "Q")
        kv0 = f.tell()
        align = 32
        for _ in range(nkv):
            k = rstr(f)
            v = rval(f, rd(f, "I"))
            if k == "general.alignment":
                align = v
        kv1 = f.tell()
        ts = []
        for _ in range(nt):
            name = rstr(f)
            dims = [rd(f, "Q") for _ in range(rd(f, "I"))]
            tt = rd(f, "I")
            off = rd(f, "Q")
            ts.append(dict(name=name, dims=dims, type=tt, off=off))
        base = (f.tell() + align - 1) // align * align
        end = os.path.getsize(path) - base
        so = sorted(ts, key=lambda t: t["off"])
        for a, b in zip(so, so[1:] + [dict(off=end)]):
            a["size"] = b["off"] - a["off"]
        f.seek(kv0)
        kv = f.read(kv1 - kv0)
    return ver, nkv, kv, ts, align, base


def pad(x: int, a: int) -> int:
    return (x + a - 1) // a * a


def main():
    if len(sys.argv) != 3:
        sys.exit("usage: convert_ctrl_bf16.py IN.gguf OUT.gguf")
    src, out = sys.argv[1], sys.argv[2]
    ver, nkv, kv, ts, align, src_base = parse(src)

    plan = []
    n_conv = 0
    bytes_saved = 0
    for t in ts:
        n = t["name"]
        if "loop_" in n and "_ctrl_" in n and t["type"] == GGML_TYPE_F32:
            ne = 1
            for d in t["dims"]:
                ne *= d
            assert t["size"] == ne * 4, (n, t["size"], ne * 4)
            new_sz = ne * 2
            plan.append((n, t["dims"], GGML_TYPE_BF16, new_sz, True, t))
            n_conv += 1
            bytes_saved += t["size"] - new_sz
        else:
            plan.append((n, t["dims"], t["type"], t["size"], False, t))

    print(f"Converting {n_conv} loop_*_ctrl_* F32 tensors -> BF16 (saves {bytes_saved / (1 << 20):.2f} MiB)")

    infos = bytearray()
    off = 0
    offs = []
    for n, dims, tt, sz, _, _ in plan:
        offs.append(off)
        nb = n.encode("utf-8")
        infos += struct.pack("<Q", len(nb)) + nb
        infos += struct.pack("<I", len(dims)) + b"".join(struct.pack("<Q", x) for x in dims)
        infos += struct.pack("<IQ", tt, off)
        off = pad(off + sz, align)

    tmp_out = out + ".tmp"
    with open(src, "rb") as sf, open(tmp_out, "wb") as df:
        df.write(b"GGUF" + struct.pack("<IQQ", ver, len(plan), nkv) + kv + infos)
        df.write(b"\0" * (pad(df.tell(), align) - df.tell()))
        dst_base = df.tell()
        for (n, dims, tt, sz, conv, t), o in zip(plan, offs):
            pad_len = dst_base + o - df.tell()
            if pad_len > 0:
                df.write(b"\0" * pad_len)
            sf.seek(src_base + t["off"])
            if conv:
                raw = sf.read(t["size"])
                assert len(raw) == t["size"]
                arr = np.frombuffer(raw, dtype="<f4")
                bf16 = f32_to_bf16_rte(arr)
                df.write(bf16.astype("<u2").tobytes())
            else:
                left = t["size"]
                while left:
                    chunk = sf.read(min(left, 64 << 20))
                    assert chunk
                    df.write(chunk)
                    left -= len(chunk)
        # trailing padding to align final file size cleanly if needed
        rem = off - (df.tell() - dst_base)
        if rem > 0:
            df.write(b"\0" * rem)

    os.replace(tmp_out, out)
    print(f"Wrote {out} ({os.path.getsize(out) / 1e9:.3f} GB, {len(plan)} tensors)")


if __name__ == "__main__":
    main()
