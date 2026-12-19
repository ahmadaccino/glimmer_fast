#!/usr/bin/env python3
"""Parity checker for glimmer_fast vs llama.cpp / llama-server artifacts.

Two modes:

  tokens  Compare greedy token ids (exact match):
            --engine-stdout FILE   parse ALL_HYBRID_IDS/ALL_DFLASH2_IDS/ALL_NOSPEC_IDS
            --engine-ids CSV       direct comma-separated ids
            --ref-ids CSV          direct llama.cpp/llama-server ids
            --ref-stdout FILE      parse ALL_REF_IDS / ALL_*_IDS / tokens:[...]
            --ref-json FILE        JSON list or dict with "tokens"/"ids"

  logits  Compare raw float32 logits (engine --dump-logits writes V=202048
          little-endian float32 after logit scale 0.196116 + tanh softcap 20):
            --engine-logits FILE
            --ref-logits FILE      raw float32 (or .npy via numpy if installed)
            --tol 0.05             max abs diff tolerance (adjust to protocol)
          Reports max/mean abs diff, cosine similarity, top-1/top-5/top-16
          agreement. Exits nonzero if top-1 differs or max_abs > tol.

Example (after obtaining reference tokens from llama.cpp / llama-server on the
same tokenized prompt):

  python3 tools/parity_check.py tokens \
    --engine-stdout bench/glimmer.log --ref-ids ref_ids.txt \
    --ref-tag hybrid

  python3 tools/parity_check.py logits \
    --engine-logits /tmp/engine_logits.f32 --ref-logits /tmp/ref_logits.f32 --tol 0.05
"""
from __future__ import annotations

import argparse
import json
import math
import re
import struct
import sys
from pathlib import Path


def parse_csv(s: str):
    return [int(x) for x in s.replace("\n", "").split(",") if x.strip()]


def parse_stdout_ids(text: str, tag: str | None, prompt_index: int = 0):
    blocks = re.split(r"^=== PROMPT_IDX .*$", text, flags=re.M)
    body = blocks[prompt_index + 1] if len(blocks) > prompt_index + 1 else text
    tags = [tag] if tag else ["HYBRID", "DFLASH2", "NOSPEC", "REF"]
    for t in tags:
        m = re.search(rf"^ALL_{t.upper()}_IDS:(.*)$", body, flags=re.M)
        if m:
            return parse_csv(m.group(1))
    # generic tokens: [...] / tokens=[...]
    m = re.search(r"(?:tokens?|ids?)\s*[:=]\s*\[([0-9,\s]+)\]", body)
    if m:
        return parse_csv(m.group(1))
    return None


def load_tokens_from_file(path: str):
    p = Path(path)
    text = p.read_text(errors="replace")
    if p.suffix.lower() == ".json":
        d = json.loads(text)
        if isinstance(d, list):
            return [int(x) for x in d]
        for k in ("tokens", "ids", "out_ids", "completion_tokens"):
            if isinstance(d, dict) and k in d and isinstance(d[k], list) and d[k] and isinstance(d[k][0], int):
                return [int(x) for x in d[k]]
        if isinstance(d, dict) and "content" in d and isinstance(d["content"], dict):
            for k in ("tokens", "ids"):
                if k in d["content"]:
                    return [int(x) for x in d["content"][k]]
        raise ValueError("no integer token list found in JSON")
    ids = parse_stdout_ids(text, None)
    if ids is not None:
        return ids
    # plain CSV file (one or multiple lines)
    return parse_csv(text)


def cmd_tokens(args):
    if args.engine_ids is not None:
        eng = parse_csv(args.engine_ids)
    elif args.engine_stdout:
        eng = parse_stdout_ids(Path(args.engine_stdout).read_text(errors="replace"), args.engine_tag, args.prompt_index)
    else:
        raise SystemExit("need --engine-stdout or --engine-ids")
    if eng is None:
        raise SystemExit("could not parse engine token ids")

    if args.ref_ids is not None:
        ref = parse_csv(args.ref_ids)
    elif args.ref_stdout:
        ref = parse_stdout_ids(Path(args.ref_stdout).read_text(errors="replace"), args.ref_tag, args.prompt_index)
    elif args.ref_file:
        ref = load_tokens_from_file(args.ref_file)
    else:
        raise SystemExit("need --ref-ids, --ref-stdout or --ref-file")
    if ref is None:
        raise SystemExit("could not parse reference token ids")

    n = min(len(eng), len(ref))
    first = next((i for i in range(n) if eng[i] != ref[i]), None)
    match = n - (1 if first is not None else 0) if n > 0 else 0
    # count exact prefix match (greedy stops matching after first divergence)
    prefix = 0
    for i in range(n):
        if eng[i] != ref[i]:
            break
        prefix += 1
    equal = (len(eng) == len(ref) and eng == ref)
    res = {
        "mode": "tokens",
        "engine_len": len(eng),
        "ref_len": len(ref),
        "exact_equal": equal,
        "prefix_match": prefix,
        "min_len": n,
        "first_diff_index": first,
        "engine_token_at_diff": eng[first] if first is not None else None,
        "ref_token_at_diff": ref[first] if first is not None else None,
        "pass": equal or (first is None and prefix == n),
    }
    print(json.dumps(res, indent=2))
    return 0 if res["pass"] else 1


def read_logits(path: str):
    p = Path(path)
    if p.suffix.lower() == ".npy":
        try:
            import numpy as np
        except Exception as e:
            raise SystemExit(f"numpy needed for .npy: {e}")
        a = np.load(str(p)).astype("float32").ravel()
        return [float(x) for x in a]
    data = p.read_bytes()
    if len(data) % 4 != 0:
        raise SystemExit(f"{path}: raw float32 size {len(data)} not divisible by 4")
    n = len(data) // 4
    return list(struct.unpack("<%df" % n, data))


def topk_indices(vals, k):
    pairs = sorted(((v, i) for i, v in enumerate(vals)), key=lambda x: (-x[0], x[1]))
    return [i for _, i in pairs[:k]]


def cmd_logits(args):
    eng = read_logits(args.engine_logits)
    ref = read_logits(args.ref_logits)
    n = min(len(eng), len(ref))
    if len(eng) != len(ref):
        print(f"WARNING: length mismatch engine={len(eng)} ref={len(ref)}; comparing first {n}", file=sys.stderr)
    if n == 0:
        raise SystemExit("empty logits")
    max_abs = 0.0
    sum_abs = 0.0
    dot = 0.0
    ne = 0.0
    nr = 0.0
    for i in range(n):
        a, b = eng[i], ref[i]
        d = abs(a - b)
        if d > max_abs:
            max_abs = d
        sum_abs += d
        dot += a * b
        ne += a * a
        nr += b * b
    cos = dot / math.sqrt(ne * nr) if ne > 0 and nr > 0 else 0.0
    k = min(16, n)
    e_top = topk_indices(eng, k)
    r_top = topk_indices(ref, k)
    e_set = set(e_top)
    top1_match = e_top[0] == r_top[0]
    top5 = len(set(e_top[:5]) & set(r_top[:5]))
    top16 = len(e_set & set(r_top))
    # softmax top1 margin sanity (avoid overflow)
    res = {
        "mode": "logits",
        "n": n,
        "max_abs_diff": max_abs,
        "mean_abs_diff": sum_abs / n,
        "cosine": cos,
        "top1_match": top1_match,
        "engine_top1": e_top[0],
        "ref_top1": r_top[0],
        "top5_overlap": top5,
        "top16_overlap": top16,
        "tol": args.tol,
        "pass": bool(top1_match and max_abs <= args.tol),
    }
    print(json.dumps(res, indent=2))
    return 0 if res["pass"] else 1


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("tokens")
    t.add_argument("--engine-stdout", default=None)
    t.add_argument("--engine-ids", default=None)
    t.add_argument("--engine-tag", default=None)
    t.add_argument("--ref-id", "--ref-ids", dest="ref_ids", default=None)
    t.add_argument("--ref-stdout", default=None)
    t.add_argument("--ref-file", default=None)
    t.add_argument("--ref-tag", default=None)
    t.add_argument("--prompt-index", type=int, default=0)
    t.set_defaults(fn=cmd_tokens)

    l = sub.add_parser("logits")
    l.add_argument("--engine-logits", required=True)
    l.add_argument("--ref-logits", required=True)
    l.add_argument("--tol", type=float, default=0.05)
    l.set_defaults(fn=cmd_logits)

    args = ap.parse_args()
    return args.fn(args)


if __name__ == "__main__":
    raise SystemExit(main())
