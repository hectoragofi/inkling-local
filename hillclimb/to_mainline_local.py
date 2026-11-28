"""Convert an unsloth looped-layout Inkling 2 GGUF to mainline inkling2_loop layout using a local mainline donor GGUF.
Usage: python -I to_mainline_local.py IN.gguf OUT.gguf DONOR_MAINLINE.gguf
Copies metadata and per-layer loop_msg_query.weight tensors from DONOR_MAINLINE.gguf (zero network requests).
"""
import os, re, struct, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gdump import rd, rstr, rval

def parse(path):
    f = open(path, "rb"); assert f.read(4) == b"GGUF"
    ver = rd(f, "I"); nt, nkv = rd(f, "Q"), rd(f, "Q"); kv0 = f.tell(); align = 32
    for _ in range(nkv):
        k = rstr(f); v = rval(f, rd(f, "I"))
        if k == "general.alignment": align = v
    kv1 = f.tell(); ts = []
    for _ in range(nt):
        name = rstr(f); dims = [rd(f, "Q") for _ in range(rd(f, "I"))]; tt = rd(f, "I"); off = rd(f, "Q")
        ts.append(dict(name=name, dims=dims, type=tt, off=off))
    base = (f.tell() + align - 1) // align * align
    end = os.path.getsize(path) - base
    so = sorted(ts, key=lambda t: t["off"])
    for a, b in zip(so, so[1:] + [dict(off=end)]):
        a["size"] = b["off"] - a["off"]
    f.seek(kv0); kv = f.read(kv1 - kv0); f.close()
    return ver, nkv, kv, ts, align, base

if len(sys.argv) not in (4, 5):
    sys.exit("usage: to_mainline_local.py IN.gguf OUT.gguf DONOR_MAINLINE.gguf [DONOR_TENSOR_REGEX]")

src, out, donor = sys.argv[1:4]
donor_rx = re.compile(sys.argv[4]) if len(sys.argv) == 5 else None
_, _, _, its, _, ibase = parse(src)
I = {t["name"]: t for t in its}
mver, mnkv, mkv, mts, malign, mbase = parse(donor)
M = {t["name"]: t for t in mts}

MOD = {"attn": "q", "k": "k", "v": "v", "mlp": "ffn"}
def rename(n):
    m = re.match(r"^(blk\.\d+)\.loop_(attn|k|v|mlp)_(down|gain|forget)\.weight$", n)
    return f"{m[1]}.loop_{MOD[m[2]]}_ctrl_{m[3]}.weight" if m else n

def raw(path, base, t):
    with open(path, "rb") as f:
        f.seek(base + t["off"])
        return f.read(t["size"])

plan = []
for t in its:
    if t["name"] in ("loop_res_query.weight", "loop_kv_res_query.weight"):
        continue
    n = rename(t["name"])
    assert n in M, f"no mainline tensor for {t['name']} -> {n}"
    assert M[n]["dims"] == t["dims"], (n, M[n]["dims"], t["dims"])
    if donor_rx and donor_rx.search(n):
        plan.append((n, M[n]["dims"], M[n]["type"], (donor, mbase, M[n])))
    else:
        plan.append((n, t["dims"], t["type"], (src, ibase, t)))

def split_rows(buf):
    row_bytes = 2304 * 4
    return [buf[i:i + row_bytes] for i in range(0, len(buf), row_bytes)]

rq = split_rows(raw(src, ibase, I["loop_res_query.weight"]))
kq = split_rows(raw(src, ibase, I["loop_kv_res_query.weight"]))
for n, mt in M.items():
    if not n.endswith("loop_msg_query.weight"):
        continue
    b = raw(donor, mbase, mt)
    q = split_rows(b)
    il = int(n.split(".")[1]); r = 2 * (il - 6)
    cand = {"attn": rq[r], "mlp": rq[r + 1], "k": kq[r], "v": kq[r + 1]}
    order = [next(k for k, v in cand.items() if v == q[j]) for j in range(4)]
    print(n, "rows =", order)
    plan.append((n, mt["dims"], mt["type"], b))

assert {p[0] for p in plan} == set(M), (set(M) - {p[0] for p in plan}, {p[0] for p in plan} - set(M))

def pad(x, a): return (x + a - 1) // a * a
infos = b""; off = 0; offs = []
for n, dims, tt, d in plan:
    sz = d[2]["size"] if isinstance(d, tuple) else len(d)
    offs.append(off)
    nb = n.encode()
    infos += struct.pack("<Q", len(nb)) + nb + struct.pack("<I", len(dims)) + b"".join(struct.pack("<Q", x) for x in dims)
    infos += struct.pack("<IQ", tt, off)
    off = pad(off + sz, malign)

with open(out, "wb") as f:
    f.write(b"GGUF" + struct.pack("<IQQ", mver, len(plan), mnkv) + mkv + infos)
    f.write(b"\0" * (pad(f.tell(), malign) - f.tell()))
    base = f.tell()
    for (n, dims, tt, d), o in zip(plan, offs):
        f.write(b"\0" * (base + o - f.tell()))
        if isinstance(d, tuple):
            p, b0, t = d
            with open(p, "rb") as sf:
                sf.seek(b0 + t["off"])
                left = t["size"]
                while left:
                    chunk = sf.read(min(left, 64 << 20))
                    assert chunk
                    f.write(chunk)
                    left -= len(chunk)
        else:
            f.write(d)
print(f"wrote {out} {os.path.getsize(out) / 1e9:.2f} GB, {len(plan)} tensors")
