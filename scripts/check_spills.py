#!/usr/bin/env python3
"""Parse `nvcc -Xptxas=-v` output and fail if ANY kernel spills registers.

The 0-spill gate is intentionally strict: every ptxas report with non-zero
`spill stores`, `spill loads`, or a non-zero stack frame fails this script.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

RE_FUNC = re.compile(r"Compiling entry function '([^']+)'")
RE_USED = re.compile(
    r"Used\s+(\d+)\s+registers.*?(\d+)\s+bytes\s+stack frame.*?"
    r"(\d+)\s+bytes\s+spill stores.*?(\d+)\s+bytes\s+spill loads"
)


def main() -> int:
    if len(sys.argv) != 2:
        print("usage: check_spills.py <ptxas.log>", file=sys.stderr)
        return 2
    log_path = Path(sys.argv[1])
    if not log_path.exists():
        print(f"ERROR: missing ptxas log {log_path}", file=sys.stderr)
        return 2
    text = log_path.read_text(errors="replace")

    funcs: dict[str, dict[str, int]] = {}
    cur = "<unknown>"
    for line in text.splitlines():
        m = RE_FUNC.search(line)
        if m:
            cur = m.group(1)
            funcs.setdefault(cur, {"regs": 0, "stack": 0, "spill_stores": 0, "spill_loads": 0})
            continue
        m = RE_USED.search(line)
        if m:
            d = funcs.setdefault(cur, {"regs": 0, "stack": 0, "spill_stores": 0, "spill_loads": 0})
            d["regs"] = max(d["regs"], int(m.group(1)))
            d["stack"] = max(d["stack"], int(m.group(2)))
            d["spill_stores"] = max(d["spill_stores"], int(m.group(3)))
            d["spill_loads"] = max(d["spill_loads"], int(m.group(4)))

    if not funcs:
        print("ERROR: no ptxas 'Used ... registers ... spill' reports found; "
              "did nvcc fail or omit -Xptxas=-v?", file=sys.stderr)
        print(text[-2000:], file=sys.stderr)
        return 1

    bad = []
    for name, d in sorted(funcs.items()):
        if d["spill_stores"] or d["spill_loads"] or d["stack"]:
            bad.append((name, d))
    max_regs = max(d["regs"] for d in funcs.values())
    print(f"[check_spills] inspected {len(funcs)} kernels; max registers = {max_regs}")
    if bad:
        print(f"[check_spills] FAIL: {len(bad)} kernel(s) have spills/stack frame:", file=sys.stderr)
        for name, d in bad:
            print(f"  {name}: regs={d['regs']} stack={d['stack']}B "
                  f"spill_stores={d['spill_stores']}B spill_loads={d['spill_loads']}B", file=sys.stderr)
        return 1
    print("[check_spills] PASS: 0 bytes spill stores, 0 bytes spill loads, 0 stack frame on all kernels")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
