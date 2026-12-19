#!/usr/bin/env python3
"""Benchmark driver for glimmer_fast on a 1x RTX 4090 (sm_89).

Preserves the qwen4_fast tools/bench_4090.py receipt format:
  suite16   - run a 16-prompt (or any) ids file through glimmer_fast_iq with
              --mode hybrid-both (nospec + dflash2 + hybrid in one process),
              parse [NOSPEC]/[DFLASH2]/[HYBRID]/[PARITY] lines, and write a
              JSON receipt next to the raw stdout log.
  single    - same parser for a one-prompt CSV invocation.

Input token ids are supplied as a text file, one prompt per line, each line a
comma-separated list of token ids (the format consumed by the engine's
--ids-file). Use the Muse-Glimmer tokenizer (`tokenizer.json` in
meta-models/Muse-Glimmer-1.5-30B) or the same template as tools/parity_check.py
to build the ids file. No network/model download happens here.
"""
from __future__ import annotations

import argparse
import json
import re
import shlex
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent


def read_ids_file(path: str):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            ids = [int(x) for x in line.split(",") if x.strip()]
            rows.append(ids)
    return rows


def parse_engine_out(stdout: str):
    rows = []
    cur = {}
    for line in stdout.splitlines():
        if line.startswith("=== PROMPT_IDX "):
            cur = {"idx": int(line.split()[2]), "parity": None, "modes": {}}
            rows.append(cur)
        elif line.startswith("[HYBRID]") or line.startswith("[DFLASH2]") or line.startswith("[NOSPEC]"):
            m_tps = re.search(r"([\d.]+)\s+tok/s", line)
            m_acc = re.search(r"avg_accept=([\d.]+)", line)
            m_tok = re.search(r"\]\s+(\d+)\s+tokens", line)
            tag = line.split("]")[0].lstrip("[").lower()
            if cur:
                cur["modes"][tag] = {
                    "tokens": int(m_tok.group(1)) if m_tok else 0,
                    "tps": float(m_tps.group(1)) if m_tps else 0.0,
                    "avg_accept": float(m_acc.group(1)) if m_acc else 1.0,
                }
        elif line.startswith("[PARITY]"):
            m = re.search(r"(\d+)/(\d+) exact match \(([^)]+)\)", line)
            if m and cur:
                cur["parity"] = {
                    "match": int(m.group(1)),
                    "n": int(m.group(2)),
                    "verdict": m.group(3),
                }
        elif line.startswith("ALL_HYBRID_IDS:") and cur:
            cur["out_ids"] = line.split(":", 1)[1]
        elif line.startswith("VRAM_USED_MIB="):
            pass
        elif line.startswith("ALL_NOSPEC_IDS:") and cur:
            cur["nospec_ids"] = line.split(":", 1)[1]
        elif line.startswith("ALL_DFLASH2_IDS:") and cur:
            cur["dflash2_ids"] = line.split(":", 1)[1]
    return rows


def primary_tag(mode: str) -> str:
    if mode in ("hybrid", "hybrid-both"):
        return "hybrid"
    if mode in ("dflash2", "both"):
        return "dflash2"
    return "nospec"


def run_suite(args, prompts):
    ids_path = args.ids_file
    cmd = [
        args.bin,
        "--model", args.model,
        "--dflash", args.dflash,
        "--ids-file", ids_path,
        "--mode", args.mode,
        "--max-new", str(args.max_new),
        "--stop-ids", args.stop_ids,
        "--max-seq", str(args.max_seq),
        "--max-verify-t", str(args.max_verify_t),
        "--pl-boost-ctx", str(args.pl_boost_ctx),
        "--pl-boost-avail", str(args.pl_boost_avail),
    ] + shlex.split(args.extra_flags)
    t0 = time.time()
    p = subprocess.run(cmd, capture_output=True, text=True)
    wall = time.time() - t0
    if p.returncode != 0:
        print("ENGINE FAILED:", " ".join(cmd), file=sys.stderr)
        print(p.stdout[-4000:], file=sys.stderr)
        print(p.stderr[-4000:], file=sys.stderr)
        sys.exit(p.returncode)

    vram_used_mib = None
    vram_total_mib = None
    m = re.search(r"VRAM_USED_MIB=([\d.]+) VRAM_TOTAL_MIB=([\d.]+)", p.stdout)
    if m:
        vram_used_mib = float(m.group(1))
        vram_total_mib = float(m.group(2))

    rows = parse_engine_out(p.stdout)
    tag = primary_tag(args.mode)
    per = []
    tps_all, acc_all = [], []
    parity_ok, parity_n = 0, 0
    for i, (ids, r) in enumerate(zip(prompts, rows)):
        st = r.get("modes", {}).get(tag, {})
        rec = {
            "id": i,
            "prompt_tokens": len(ids),
            "tokens": st.get("tokens", 0),
            "tps": st.get("tps", 0.0),
            "avg_accept": st.get("avg_accept", 1.0),
        }
        if r.get("parity"):
            rec["parity"] = r["parity"]
            parity_n += 1
            if r["parity"]["verdict"].startswith("0-DIFF"):
                parity_ok += 1
        if st.get("tps", 0.0) > 0:
            tps_all.append(rec["tps"])
        acc_all.append(rec["avg_accept"])
        if r.get("out_ids"):
            rec["out_ids"] = r["out_ids"]
        per.append(rec)

    summary = {
        "label": args.label,
        "mode": args.mode,
        "max_new": args.max_new,
        "flags": shlex.split(args.extra_flags),
        "avg_tps": round(sum(tps_all) / max(1, len(tps_all)), 1),
        "min_tps": round(min(tps_all), 1) if tps_all else 0.0,
        "peak_tps": round(max(tps_all), 1) if tps_all else 0.0,
        "avg_accept": round(sum(acc_all) / max(1, len(acc_all)), 3),
        "parity_ok": parity_ok,
        "parity_n": parity_n,
        "vram_used_mib": vram_used_mib,
        "vram_total_mib": vram_total_mib,
        "wall_s": round(wall, 1),
        "cmd": cmd,
        "prompts": per,
    }
    out = {"summary": summary, "prompts": per}
    if args.out:
        Path(args.out).write_text(json.dumps(out, indent=2))
        Path(args.out + ".log").write_text(p.stdout)
        if p.stderr:
            Path(args.out + ".err.log").write_text(p.stderr)
    print(json.dumps(summary, indent=2))
    return 0


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p):
        p.add_argument("--bin", default="./glimmer_fast_iq")
        p.add_argument("--model", default="/root/models/Muse-Glimmer-1.5-30B-Uncensored-IQ4_XS.gguf")
        p.add_argument("--dflash", default="/root/models/dflash-Muse-Glimmer-1.5-30B-Q4_0.gguf")
        p.add_argument("--label", required=True)
        p.add_argument("--mode", default="hybrid-both")
        p.add_argument("--max-new", type=int, default=256)
        p.add_argument("--max-seq", type=int, default=32768)
        p.add_argument("--max-verify-t", type=int, default=128)
        p.add_argument("--pl-boost-ctx", type=int, default=17)
        p.add_argument("--pl-boost-avail", type=int, default=256)
        p.add_argument("--stop-ids", default="200001,200008")
        p.add_argument("--extra-flags", default="")
        p.add_argument("--out", default="")

    s = sub.add_parser("suite16")
    common(s)
    s.add_argument("--ids-file", default="/root/models/suite16.ids")
    s.add_argument("--limit", type=int, default=0)

    o = sub.add_parser("single")
    common(o)
    o.add_argument("--ids", required=True)

    args = ap.parse_args()
    if args.cmd == "suite16":
        prompts = read_ids_file(args.ids_file)
        if args.limit:
            prompts = prompts[: args.limit]
        if not prompts:
            print("empty ids file", file=sys.stderr)
            return 2
        return run_suite(args, prompts)
    else:
        ids = [int(x) for x in args.ids.split(",") if x.strip()]
        with tempfile.NamedTemporaryFile("w", suffix=".ids", delete=False) as tf:
            tf.write(",".join(str(x) for x in ids) + "\n")
            args.ids_file = tf.name
        return run_suite(args, [ids])


if __name__ == "__main__":
    raise SystemExit(main())
