#!/usr/bin/env python3
"""Build the three Phase-1 benchmark prompt id files on the GPU host.

Requires the Muse-Glimmer tokenizer files (from
meta-models/Muse-Glimmer-1.5-30B): tokenizer.json, chat_template.jinja.
Renders the official chat template (stripping transformers' {% generation %}
assistant-mask tags) with reasoning_effort=low, tokenizes, and writes one
comma-separated token id line per prompt into --out-dir:

  chat.ids   - short conversational question
  code.ids   - coding task
  edit.ids   - verbatim-copy/edit prompt (exercises SAM wide lookup windows)

Usage:
  python3 tools/make_prompts.py --tokenizer-json /root/models/tokenizer/tokenizer.json \
      --chat-template /root/models/tokenizer/chat_template.jinja \
      --out-dir /root/models/bench_prompts
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import jinja2
from tokenizers import Tokenizer

PROMPTS = {
    "chat": (
        "Explain in two concise paragraphs why the sky is blue and why sunsets "
        "are red. Keep the answer under 180 words."
    ),
    "code": (
        "Write a Python function merge_intervals(intervals) that merges "
        "overlapping closed intervals. Include a docstring and two assert-based "
        "examples. Output only the Python code block."
    ),
    "edit": (
        "Output the following configuration file EXACTLY as given, changing only "
        "every occurrence of the word TODO to DONE. Do not add explanations, "
        "markdown fences, or extra blank lines.\n\n"
        + "\n".join(
            [
                "[service]",
                "name = glimmer-worker",
                "workers = 8",
                "retry_limit = 5  # TODO tune after load test",
                "queue = jobs.critical",
                "queue = jobs.default",
                "timeout_ms = 2500",
                "log_level = info  # TODO switch to warn in prod",
                "health_path = /healthz",
                "metrics_path = /metrics",
                "max_inflight = 64",
                "batch_size = 16",
                "prefetch = 4",
                "checkpoint_dir = /var/lib/glimmer/checkpoints",
                "cache_dir = /var/lib/glimmer/cache",
                "region = us-west-2",
                "zone = us-west-2a",
                "endpoint = https://api.example.invalid/v1/events",
                "retry_backoff_ms = 250",
                "jitter = true",
                "shutdown_grace_s = 20",
                "[ring]",
                "size = 4096",
                "evict = lru",
                "prefetch_pages = 128",
                "writeback_every_ms = 100",
                "sync_on_commit = true",
                "[telemetry]",
                "enabled = true  # TODO add tracing sampling",
                "sample_rate = 0.10",
                "export_interval_s = 30",
                "labels = service,region,zone,queue",
                "[limits]",
                "max_connections = 2048",
                "max_body_bytes = 1048576",
                "max_header_count = 64",
                "max_request_s = 30",
                "max_batch_items = 512",
                "max_retry_attempts = 8",
                "[notes]",
                "owner = platform-reliability",
                "runbook = docs/runbooks/glimmer-worker.md",
                "last_review = 2026-02-14",
                "checklist = validate,canary,rollout,observe,close",
                "reminder = keep this file byte-identical except TODO markers",
            ]
        )
        * 2
    ),
}


def render_chat(template_path: Path, user_content: str, reasoning_effort: str = "low") -> str:
    src = template_path.read_text(encoding="utf-8")
    src = re.sub(r"\{\%-?\s*(?:end)?generation\s*-?\%\}", "", src)
    env = jinja2.Environment()

    def raise_exception(msg):
        raise ValueError(msg)

    env.globals["raise_exception"] = raise_exception
    tmpl = env.from_string(src)
    return tmpl.render(
        messages=[{"role": "user", "content": user_content}],
        add_generation_prompt=True,
        reasoning_effort=reasoning_effort,
        bos_token="<|begin_of_text|>",
        eos_token="<|end_of_text|>",
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer-json", default="/root/models/tokenizer/tokenizer.json")
    ap.add_argument("--chat-template", default="/root/models/tokenizer/chat_template.jinja")
    ap.add_argument("--out-dir", default="/root/models/bench_prompts")
    args = ap.parse_args()
    tok = Tokenizer.from_file(args.tokenizer_json)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = {}
    for name, content in PROMPTS.items():
        text = render_chat(Path(args.chat_template), content)
        enc = tok.encode(text, add_special_tokens=False)
        ids = list(enc.ids)
        (out_dir / f"{name}.ids").write_text(",".join(map(str, ids)) + "\n")
        (out_dir / f"{name}.txt").write_text(text)
        meta[name] = {
            "n_tokens": len(ids),
            "first_ids": ids[:20],
            "last_ids": ids[-20:],
            "decoded_prefix": tok.decode(ids[:60]),
        }
        print(f"{name}: {len(ids)} tokens, first={ids[:8]}")
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    (out_dir / "suite3.ids").write_text(
        "".join((out_dir / f"{n}.ids").read_text() for n in ("chat", "code", "edit"))
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
