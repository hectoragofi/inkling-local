# 107K needle-in-a-haystack verification against restored doc2 slot (port 8091).
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bench

DOC2_TOKENS = bench.DOC2_TOKENS
NEEDLES = [
    (
        "code1_32pct",
        "\n\nWhat is secret code number 1 that appears in the document? Reply with only the code.",
        ["LFXCTNCS"],
    ),
    (
        "code2_50pct",
        "\n\nWhat is secret code number 2 that appears in the document? Reply with only the code.",
        ["BPCDP3EI"],
    ),
    (
        "all_codes_incl_82pct",
        "\n\nList every secret code number and its value that appears in the document. Answer briefly.",
        ["LFXCTNCS", "BPCDP3EI", "W8UO9B4K"],
    ),
]

def run(cfg_path):
    cfg = json.load(open(cfg_path))
    os.makedirs(os.path.join(bench.HERE, "logs"), exist_ok=True)
    logpath = os.path.join(bench.HERE, "logs", cfg["name"] + ".needle107k.server.log")
    p = bench.start(cfg, logpath)
    passed = 0
    try:
        doc = json.load(open(DOC2_TOKENS))
        for name, suffix, expected in NEEDLES:
            bench.req("/slots/0?action=restore", {"filename": "doc2"})
            suf = bench.req("/tokenize", {"content": suffix})["tokens"]
            r = bench.req("/completion", {
                "prompt": doc + suf,
                "n_predict": 1024,
                "temperature": 0.0,
                "cache_prompt": True,
            })
            content = r.get("content", "")
            ok = all(code in content for code in expected)
            if ok:
                passed += 1
            print(json.dumps({
                "needle": name,
                "ok": ok,
                "expected": expected,
                "content": content.strip()[:200],
            }), flush=True)
    finally:
        bench.stop(p)
    print(f"NEEDLE107K {passed}/{len(NEEDLES)}", flush=True)
    if passed != len(NEEDLES):
        sys.exit(1)

if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: needle107k.py <config.json>")
    run(sys.argv[1])
