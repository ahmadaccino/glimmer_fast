# glimmer_fast

Phase 1 of a self-contained CUDA IQ speculative inference engine for
**Muse-Glimmer-1.5-30B** on **1× RTX 4090 (Ada, `sm_89`)**, ported from the
working idioms of [`qwen4_fast`](../qwen4_fast) at `bf301c5`
(`feat/rtx4090-speedups`).

Target: `AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF` `IQ3_XXS` (11.13 GB,
primary), `IQ4_XS` (15.21 GB), and stock `meta-models/Muse-Glimmer-1.5-30B-GGUF`
`Q4_K`, paired with the official Meta DFlash-2 drafter
`meta-models/Muse-Glimmer-1.5-30B-assistant` (GGUF conversion:
`ggml-org/Muse-Glimmer-1.5-30B-GGUF` `dflash-*.gguf`, architecture `dflash`).

> **Status (honest):** Host-side C++17 unit tests compile and pass on macOS
> (435/435) against the real cached `Muse-Glimmer-1.5-30B-Uncensored-IQ4_XS.gguf`.
> **Verified on a rented 1× RTX 4090** (Vast.ai, CUDA 12.6): `make sm89`
> compiles, `make spills` reports **0 spills / 0 stack frame** across 152
> kernels (max 56 registers), greedy tokens match `llama.cpp` **64/64 exact**
> on chat/code/edit prompts at IQ3_XXS, speculative modes are **0-DIFF** vs
> nospec, and benchmarks are recorded in `bench/4090_*.json`. Details are in
> [RTX 4090 verification results](#rtx-4090-verification-results). Logits are
> close but not bit-exact (see results); the macOS host has no `nvcc`/GPU, so
> the macOS-only caveats are listed in `result.md` of the task folder.

---

## What is in Phase 1

- **Target model (Muse-Glimmer-1.5-30B dense text decoder, vision/mmproj ignored):**
  - `hidden_size = 6656`, `intermediate_size = 19968`, `num_hidden_layers = 52`,
    `vocab_size = 202048`; untied `token_embd.weight` and `output.weight`.
  - GQA: `32` Q heads, `2` KV heads (`16` Q/KV), `head_dim = 128`;
    `q_proj`/`gate_proj` `[4096, 6656]`, `k_proj`/`v_proj` `[256, 6656]`,
    `o_proj` `[6656, 4096]`.
  - **39 sliding-window attention layers** (`window = 2048`) **with RoPE**
    (`theta = 500000.0`) and **13 full-attention NoPE layers**
    (`layers 3, 7, 11, ..., 51`, i.e. `(layer + 1) % 4 == 0`). NoPE layers get
    no RoPE at all; they are still causal full attention.
  - Q/K **weightless** RMSNorm per head with Q scaled by `3.87`; GGUF has this
    folded into `attn_q_norm.weight` (verified all `3.87` in the cached file)
    and `attn_k_norm.weight` (all `1.0`).
  - Four sandwich RMSNorms per layer: pre-attn / pre-FFN use `eps = 1e-5`,
    post-attn / post-FFN use `eps = 1e-8`. GGUF centered norms have `+1`
    folded in (`weight + 1` at conversion), so the engine applies standard
    weighted RMSNorm with the GGUF weights.
  - Attention output gate: `sigmoid(attn_gate(x)) * attn_out` before `o_proj`
    (gate is computed from the pre-attention normalized hidden state).
  - SwiGLU MLP (`ffn_gate`, `ffn_up`, `ffn_down`), no MoE / GDN / hyper-connections / PLE.
  - Embedding: weightless RMSNorm (`eps = 1e-5`) on target token embeddings.
  - Final: weighted RMSNorm (`output_norm.weight`, `eps = 1e-5`), `output.weight`,
    logits scaled by `0.19611613513818404` then `20 * tanh(x / 20)` softcap.
- **DFlash-2 drafter (`dflash` GGUF, official Muse-Glimmer-1.5-30B assistant):**
  - 5 layers, `hidden_size = 6656`, `intermediate_size = 19968`, `32` Q heads,
    `8` KV heads, `head_dim = 128`; **non-causal sliding-window attention 2048**
    with learned Q/K norms and RoPE theta `500000`.
  - Grouped dynamic convolutions: kernel `2`, group `16` (416 groups; coeff
    dimension `2*2*416 = 1664`), base kernels `[2 sides, 2 taps, 6656]`.
  - Top-16 candidate selection + rank-256 selector
    (`selector_hidden` [256×6656], `selector_predecessor/successor` [202048×256]).
  - `block_size = 16`, `mask_token_id = 201818`; block slot 0 is the anchor
    token, slots 1..15 are mask tokens and predict 15 draft tokens. Chain
    drafting starts at length 16.
  - Context encoder `fc` `[6656, 33280]` consumes target taps in order from HF
    layer outputs `[1, 13, 25, 37, 49]` (Meta drafter GGUF 1-indexed
    `[2, 14, 26, 38, 50]`), then `enc.output_norm.weight` RMSNorm; `output_norm`
    is the decoder final norm. Shares target `token_embd` (raw for anchor/mask
    embeddings, no embedding RMSNorm) and target `output.weight` lm head.
- **SAM prompt lookup + wide verbatim-copy windows:**
  - Suffix Automaton `SamLookup` (exact longest suffix ≥ 3 tokens, O(1)
    amortized append, freshest occurrence).
  - qwen4_fast wide-window policy: `--pl-boost-ctx 17`, `--pl-boost-avail 256`,
    verify widths `1, 16, 32, 64, 128`; AIMD `pl_win` doubling on full accept,
    halving on `< 50%` accept.
- **CUDA graphs** captured for:
  - verify widths `1, 16, 32, 64, 128` (target forward + lm-head argmax),
  - DFlash-2 draft block (length 16),
  - commit widths `1..16, 32, 64, 128` (drafter context commit).
  - Graphs never contain cuBLAS calls (decode/verify direct quant-matvec chunks);
    prefill uses the cuBLAS BF16-TC path outside graphs.
- **GGUF loader + RoPE de-interleaver:**
  - Direct GGUF v3 reader (single file), pure C++17, shared by host tests and
    CUDA engine. Reads target and `dflash` GGUFs; validates metadata, tensor
    names, shapes, types against the verified Muse-Glimmer config.
  - Target Q/K weights: llama.cpp GGUF stores **interleaved RoPE layout**;
    qwen4_fast kernels use **rotate-half**. `csrc/rope_layout.hpp` implements
    and tests the exact permutation (`new_row[d] = old_row[perm(d)]`,
    `perm(d) = 2d` for `d < 64`, `2(d-64)+1` otherwise), applied per head at
    load time to quantized rows verbatim (all 13 quant formats preserved).
  - Drafter Q/K weights are already rotate-half layout in `dflash` GGUF
    (confirmed by llama.cpp `conversion/muse_glimmer.py`) and are **not**
    permuted.
- **Mixed quant types reused from qwen4_fast / GGML:**
  - 13 matvec kernels: `Q8_0`, `Q4_0`, `IQ4_NL`, `IQ4_XS`, `Q4_K`, `Q5_K`,
    `Q6_K`, `IQ3_S`, `IQ3_XXS`, `IQ2_S`, `IQ2_XS`, `IQ2_XXS`, `IQ1_M`
    (plus BF16/F32 fallbacks).
  - Verified cached IQ4_XS tensor type counts: 365 IQ4_XS, 52 Q5_K (`attn_v`),
    1 Q6_K (`output.weight`), 313 F32 (norms/conv bases).
  - IQ3_XXS profile expectations: `q`/`k` IQ2_S, `v` Q4_K, `attn_output` and
    `token_embd` IQ3_S, `lm_head` Q5_K.
- **Tools:** `tools/bench_4090.py` (qwen4_fast-compatible JSON receipt format),
  `tools/parity_check.py` (greedy tokens + logits), `tools/run_4090.sh`
  (build → 0-spill → host tests → bench → optional parity), `scripts/check_spills.py`.

### Out of scope for Phase 1 (structured for Phase 2/3)
- EXL3 quant (Phase 2), 2×4090 TP=2 (Phase 3).
- Sampling (`temperature`/`top_p`/`top_k`): Phase 1 implements greedy argmax only.
- Vision/mmproj towers (ignored; target GGUF only carries text tensors).
- Safetensors drafter loading (requires a `dflash` GGUF; official GGUF exists).
- Target SWA layers currently use a full BF16 KV cache (simpler and enables
  parity; a sliding-ring cache is a straightforward memory optimization).

---

## Repository layout

```
csrc/glimmer_format.hpp     Muse-Glimmer + DFlash-2 constants, schedule, GGML types
csrc/layer_schedule.hpp     39 SWA / 13 full NoPE list + tap layers [1,13,25,37,49]
csrc/gguf_loader.hpp        Pure C++17 GGUF v3 parser + target/drafter validators
csrc/rope_layout.hpp        GGUF interleaved -> rotate-half row permutation + refs
csrc/sam_lookup.hpp         SAM lookup + wide-window trigger/plan policy
csrc/ggml_iq_common.cuh     Copied GGML quant blocks + 13-type dot/dequant (from qwen4_fast)
csrc/ggml_iq_tables.cuh     GGML IQ codebook tables (from qwen4_fast)
csrc/exl3_loader.hpp        EXL3 safetensors/config loader + host codebook/tile helpers
csrc/exl3_kernels.cuh       sm_89 EXL3 mma.m16n8k16 GEMM + Hadamard kernels
csrc/quant_matvec.cuh       Quant MMVQ (B_TOK 1/8/16), dequant tile -> BF16, gathers
csrc/kernels_glimmer.cuh    RMSNorm, QK norm+RoPE, target/drafter attention, convs,
                            top-16, selector, softcap argmax
csrc/engine_glimmer.cu      GGUF load, dense 52-layer forward, DFlash-2 block-16
                            draft/commit, SAM hybrid loop, CUDA graphs, CLI
tests/test_glimmer_host.cpp Host tests (no CUDA)
tools/bench_4090.py         Suite benchmark + JSON receipt
tools/parity_check.py       Token/logit parity vs llama.cpp / llama-server artifacts
tools/run_4090.sh           One-shot 4090 verification pipeline
scripts/check_spills.py     Strict 0-spill parser for nvcc -Xptxas=-v logs
Makefile                    sm89 / spills / test / bench
```

---

## Host unit tests (compile and pass on macOS)

```bash
make test
# or:
clang++ -std=c++17 -O2 -Wall -Wextra -I csrc tests/test_glimmer_host.cpp -o /tmp/test_glimmer_host
/tmp/test_glimmer_host
```

The test suite covers:
1. **Layer schedule**: 39 SWA + RoPE, 13 full NoPE at `3,7,...,51`, tap layers
   `[1,13,25,37,49]` / 1-indexed `[2,14,26,38,50]`, all taps on SWA layers.
2. **RoPE de-interleaver**: permutation bijection/inverse, quantized-row
   roundtrip, explicit `g[2i]=h[i], g[2i+1]=h[64+i]` check, and equivalence of
   rotate-half RoPE on the de-interleaved vector vs interleaved RoPE on the
   GGUF vector at positions including 2048 and 1048575.
3. **SAM lookup + wide windows**: repeated-span longest suffix, continuation
   block construction, `--pl-boost-ctx 17`/`--pl-boost-avail 256` tier updates
   (128/64/32/16), `T` selection from available copied span/remaining tokens,
   max-seq guard, AIMD window changes.
4. **Real cached GGUF**: parses
   `~/.cache/huggingface/hub/models--AtomicChat--Muse-Glimmer-1.5-30B-Uncensored-GGUF/snapshots/be02fed9b4b2145d47068a2589e4cfcfef374b56/Muse-Glimmer-1.5-30B-Uncensored-IQ4_XS.gguf`
   (override with `GLIMMER_TARGET_GGUF=...`), validates 731 tensors, metadata,
   type counts, exact data-section/file-size match, `attn_q_norm` = 3.87,
   `attn_k_norm` = 1.0, shifted sandwich norms vs unshifted final norm.
5. **Synthetic `dflash` GGUF header**: exact 81-tensor drafter layout and
   metadata validation (block 16, conv 2/16, rank 256, top-16, target layers
   `[2,14,26,38,50]`, causal=false).
6. **Quant layout table** for all 13 GGML types.

Last local run: **435 passed, 0 failed**.

---

## RTX 4090 verification results

Run on Vast.ai instance `66806069` (1× NVIDIA GeForce RTX 4090, 24,564 MiB,
driver 615.71.09, CUDA 12.6 / nvcc V12.6.85, 80 GB disk, 62 GB RAM):

- **Build:** `make sm89` succeeds with `nvcc -arch=sm_89`.
- **0-spill gate:** `make spills` PASS — 152 kernels, max 56 registers,
  0 bytes spill stores, 0 bytes spill loads, 0 stack frame on every kernel
  (fixed a 48 B stack frame in `k_qknorm_rope` by precomputing the theta=500000
  RoPE inv_freq table + double range reduction).
- **Weights:** `AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-IQ3_XXS.gguf`
  (11,142,406,592 B) + `ggml-org/.../dflash-Muse-Glimmer-1.5-30B-Q4_0.gguf`
  (1,573,620,736 B); target 731 tensors and drafter 81 tensors both validate;
  drafter loads and drafts block size 16.
- **VRAM:** 13,397 MiB used / 24,155 MiB total at `--max-seq 4096` (receipts).
- **Host tests:** Mac mini `make test` 435/435 pass after all fixes.
- **Parity vs `llama.cpp` (master `6e57182`, CUDA sm_89, public API greedy):**
  - IQ3_XXS greedy tokens: **64/64 exact** for chat (166 prompt tok),
    **64/64 exact** for code (174), **64/64 exact** for edit (854).
  - Logits (chat prompt): `max_abs_diff = 0.4082`, `mean_abs_diff = 0.0554`,
    `cosine = 0.999980`, top-1 / top-5 / top-16 all exact; close but not
    bit-identical (different quantized kernel accumulation).
  - Speculative modes vs nospec: **214/214 0-DIFF** (chat), **256/256 0-DIFF**
    (code), **512/512 0-DIFF** (edit).
- **Benchmarks (`--mode hybrid-both`, `--max-seq 4096`, IQ3_XXS + DFlash-2):**

  | Workload | Prompt tok | max_new | nospec tok/s | dflash2 tok/s (avg_accept) | hybrid tok/s (avg_accept) | VRAM |
  |---|---:|---:|---:|---:|---:|---:|
  | chat | 166 | 256 (214 out) | 58.3 | 49.9 (3.100) | 49.2 (3.056) | 13,397 MiB |
  | code | 174 | 256 | 57.5 | 54.1 (3.481) | 54.2 (3.481) | 13,397 MiB |
  | edit/verbatim-copy | 854 | 512 | 43.3 | 122.3 (8.286) | 120.4 (9.827) | 13,397 MiB |

  DFlash-2 acceptance is **not** near zero (3.1–8.3); on chat/code acceptance
  is below break-even vs nospec (verify T=16 cost), while on edit DFlash-2 is
  **2.82×** and hybrid **2.78×** nospec. Hybrid did not beat DFlash-2 on this
  edit prompt because of early mismatches (TODO edits) on wide windows; an
  adaptive verify-width cap keeps it close. Full receipts are under `bench/`.

## Phase 2 (branch `feat/phase2-exl3-speedups`)

Goal: faster speculative verify on 1× RTX 4090 while keeping **bit-identical**
0-DIFF parity with Phase 1 / llama.cpp and 0 spills.

### What was tried and why the final design is exact-MMVQ

1. **Fused dequant → FP16 Tensor Core verify** (`mma.sync m16n8k16`) was
   prototyped: it removed the per-token quantized dot work, but its numerics
   (FP16-rounded weights/activations) changed greedy tokens within ~20 tokens
   on the chat prompt (vs llama.cpp), so it cannot satisfy the 0-DIFF gate.
2. **Exact MMVQ with shared-memory X staging** (`csrc/mmvq_smem.cuh`,
   `csrc/mmvq_smem_v2.cuh`) keeps the Phase 1 arithmetic *exactly* (same
   `dot256_sub8_typed` decode, same integer dp4a sum, same per-token float
   expression, same modulo-4 super-block fan-in and butterfly reduction), and
   only changes data movement:
   - v2: X_q8 is quantized into a padded 48-byte block layout
     (`k_quantize_bf16_to_q8_pad`), staged per K-chunk in shared memory and
     loaded with 16-byte vector loads; a block owns 32–64 weight rows
     (RL=1/2 rows per lane) so X loads are reused across rows.
   - B=16 verify uses `BMAX=16, RL=2` (0 spills, 186 regs); B=1 decode keeps
     the Phase 1 `k_mmvq_warp` kernel (bit-identical arithmetic).
   - Target `wq/wk/wv/wgate` are fanned out on 4 CUDA streams after one shared
     X quantization (the small wk/wv/wgate matmuls no longer idle 95% of SMs).
   - X quantization is shared across matmuls that consume the same input
     (`matmul_preq`).
   - Verify widths T=32/64/128 are supported (exact) by running 16-token
     passes inside the same kernel launch; weights are re-read per 16 tokens,
     so T=16 is the fastest verify width per token.

### Measured (RTX 4090, IQ3_XXS + DFlash-2, `--mode hybrid-both`, `--max-verify-t 128`)

| Workload | nospec P1 → P2 | dflash2 P1 → P2 | hybrid P1 → P2 | parity |
|---|---:|---:|---:|---|
| chat | 58.3 → 60.4 tok/s | 49.9 → 74.9 | 49.2 → 74.0 | 214/214 0-DIFF PASS |
| code | 57.5 → 59.7 tok/s | 54.1 → 81.3 | 54.2 → 81.6 | 256/256 0-DIFF PASS |
| edit | 43.3 → 44.6 tok/s | 122.3 → 174.6 | 120.4 → 180.6 | 512/512 0-DIFF PASS |

- `make spills` PASS (228 kernels, 0 bytes spill stores/loads/stack).
- Greedy nospec tokens on chat/code/edit are **bit-identical** to Phase 1 and
  match `llama.cpp` 64/64 exact on all three prompts (re-verified).
- Step profile (`bench/4090_p2_profile.txt`): T=1 verify ~14.5 ms, T=16 verify
  ~35.4 ms (was ~61 ms in Phase 1), DFlash-2 draft block ~4.9 ms, commit ~0.6 ms.
- Receipts: `bench/4090_p2_chat.json`, `bench/4090_p2_code.json`,
  `bench/4090_p2_edit.json`, `bench/4090_p2_profile.txt`.

### EXL3 (2.5–3.0 bpw)

Implemented on branch `feat/phase2-exl3` (PR #3, targeting
`feat/phase2-exl3-speedups`):

- **Loader (`csrc/exl3_loader.hpp`)**: pure C++17 `.safetensors` shard reader +
  `config.json` validator for Muse-Glimmer-1.5-30B EXL3. Handles all 52
  layers × 8 linears (`trellis`/`suh`/`svh`/`mul1` markers), BF16 embeddings
  (`embed_tokens`), BF16 centered sandwich norms (`+1` folded at load), final
  norm unshifted, weightless QK-norm (Q scaled `3.87`), and the 6 bpw padded
  `lm_head` (`N=202048`, `Npad=202112`, Hadamard block padding).
  - Trellis formats: 2.5 bpw fractional (`KA=2`, mask `0xAAAA`, 40 uint16/tile),
    3.0 bpw integer (48 uint16/tile), 6.0 bpw integer (96 uint16/tile);
    mul1 procedural codebook (`0x83DCD12D`, `0x1eee`/`0xc931` fp16 FMA).
    Tensor-core 16×16 tile permutation and 16-bit sliding-window codebook
    extraction match `turboderp-org/exllamav3` (MIT) exactly.
  - Hadamard convention: `xh = (x * suh) @ H_128`, `y = (C @ H_128) * svh`,
    scale `1/sqrt(128)` per 128-block.
- **Native sm_89 kernels (`csrc/exl3_kernels.cuh`)**:
  - `mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32` EXL3 GEMM for
    T=1 decode and T=16/32/64/128 verify (`MT=1/2/4/8` 16-row tiles).
  - Tiled FP16 `Xh` (`[K/16][M_pad][16]`), 5–12-stage `cp.async` ring for
    contiguous A tiles and warp-private 16B weight-tile copies into shared
    memory; mul1 windows decoded from shared words; 0 register spills, 243 kernels).
  - Deterministic split-K (partition depends only on shape, never on token
    count) with fixed-order FP32 epilogue reduction + output Hadamard + `svh`;
    identical arithmetic for T=1/16/32/64/128 → **0-DIFF** speculative modes.
  - DFlash-2 Q4_0 drafter + SAM hybrid share the EXL3 target `lm_head` and
    BF16 `token_embd`; GGUF IQ3_XXS path remains unchanged.
- **CLI**: `--model <dir-with-safetensors>` auto-detects EXL3,
  `--format auto|gguf|exl3` overrides.

#### Measured on RTX 4090 + DFlash-2 (`--mode hybrid-both`, `--max-seq 4096`, `--max-verify-t 128`)

Model: `Derpyhue/Muse-Glimmer-1.5-30B-Uncensored-exl3-2.5bpw-H6-SH`
(2.5 bpw layers, 6 bpw `lm_head`, 10.78 GiB language weights).

| Workload | IQ3_XXS P2 nospec / dflash2 / hybrid | EXL3 nospec / dflash2 / hybrid | hybrid speedup | parity |
|---|---:|---:|---:|---|
| chat | 60.4 / 74.9 / 74.0 tok/s | 48.4 / 109.5 / **108.3** tok/s (avg_accept 2.859) | 1.46× | 203/203 0-DIFF PASS |
| code | 59.7 / 81.3 / 81.6 tok/s | 47.9 / 239.8 / **235.3** tok/s (6.244) | 2.88× | 256/256 0-DIFF PASS |
| edit | 44.6 / 174.6 / 180.6 tok/s | 38.0 / 238.9 / **288.2** tok/s (9.830) | 1.60× | 512/512 0-DIFF PASS |

- Step profile (`bench/4090_exl3_profile.txt`, reps=5): verify T=1 18.94 ms,
  T=16 19.25 ms (831 tok/s equivalent; only 1.6% slower than T=1), T=32
  23.58 ms, T=64 37.27 ms, T=128 69.45 ms; DFlash-2 draft block 4.75 ms;
  commit n=16 0.61 ms. VRAM 13,921 / 24,155 MiB at `--max-seq 4096`.
- `make spills` PASS: 243 kernels, 0 bytes spill stores/loads, 0 stack frame
  (max 218 registers overall; EXL3 GEMM 48–98 regs).
- `make test` (macOS): **2038 passed, 0 failed** (new JSON, mul1 codebook,
  trellis packing/permutation/window math, Hadamard, synthetic safetensors
  tests). On the 4090 with `GLIMMER_EXL3_DIR` pointing at the real model:
  2969 passed, 1 failed only because the cached IQ4_XS GGUF fixture is not
  present on that host.
- **EXL3 nospec parity vs `exllamav3` reference (1.7.4 built on the 4090):**
  greedy 64/64 exact on chat, code, and edit; first-step logits cosine
  0.99995–0.99997, top-1 exact (tokens 328/328/328), top-5 5/5 on all three.
  exllamav3 reference nospec decode is 58.5–59.0 tok/s on this model vs
  engine nospec 48.4 / 47.9 / 38.0 tok/s (BF16 activations vs exllamav3
  FP32/FP16 and exllamav3's dedicated GEMV path); engine hybrid is
  108.3 / 235.3 / 288.2 tok/s.
- Receipts: `bench/4090_exl3_chat.json`, `bench/4090_exl3_code.json`,
  `bench/4090_exl3_edit.json`, `bench/4090_exl3_profile.txt`.

## Verifying on a 1× RTX 4090

The commands below are the exact ones used on the Vast.ai 1× RTX 4090. They
can be rerun from the repo root; the single one-liner is:

```bash
# From the repo root on the 4090 host:
MODEL_GGUF=/root/models/Muse-Glimmer-1.5-30B-Uncensored-IQ4_XS.gguf \
DFLASH_GGUF=/root/models/dflash-Muse-Glimmer-1.5-30B-Q4_0.gguf \
IDS_FILE=/root/models/suite16.ids \
OUT=bench/4090_phase1.json \
./tools/run_4090.sh
```

Individual steps:

```bash
# 1) Compile sm_89 and enforce 0 register spills (fail-fast)
make spills

# 2) Host tests (can also run on the 4090 host)
make test

# 3) Build + run a kernel-latency / T=16 verify sanity check
./glimmer_fast_iq --model "$MODEL_GGUF" --dflash "$DFLASH_GGUF" \
  --mode hybrid-both --ids "200000,1234,5678,200001" --max-new 64 --max-seq 4096

# 4) Suite benchmark -> JSON receipt + raw logs
python3 tools/bench_4090.py suite16 \
  --bin ./glimmer_fast_iq --model "$MODEL_GGUF" --dflash "$DFLASH_GGUF" \
  --ids-file "$IDS_FILE" --mode hybrid-both --max-new 256 --max-seq 32768 \
  --max-verify-t 128 --pl-boost-ctx 17 --pl-boost-avail 256 \
  --stop-ids 200001,200008 --label muse-glimmer-4090-phase1 \
  --out bench/4090_phase1.json

# 5) Logits parity (engine dump vs llama.cpp / llama-server float32 logits)
./glimmer_fast_iq --model "$MODEL_GGUF" --dflash "$DFLASH_GGUF" \
  --ids "$PROMPT_IDS_CSV" --dump-logits /tmp/engine_logits.f32
python3 tools/parity_check.py logits \
  --engine-logits /tmp/engine_logits.f32 --ref-logits /tmp/ref_logits.f32 --tol 0.5

# 6) Greedy token parity
python3 tools/parity_check.py tokens \
  --engine-stdout bench/4090_phase1.json.log \
  --ref-file /root/models/ref_ids.txt --ref-tag hybrid
```

Notes for the 4090 run:
- `make spills` uses `-Xptxas=-v` and fails if **any** kernel reports non-zero
  spill stores/loads or stack frame.
- `--max-seq` default is 32768 (full BF16 KV cache for all 52 layers ≈ 1.74 GiB
  at 32K; IQ4_XS weights 15.2 GiB + drafter ~1.57 GiB + codebooks ~0.21 GiB +
  scratch ≈ 19.5 GiB total — fits a 24 GB 4090; use `--max-seq 16384` if tight).
- `bench_4090.py` expects an ids file: one prompt per line, comma-separated
  token ids, built with the Muse-Glimmer tokenizer/chat template
  (`tokenizer.json` in `meta-models/Muse-Glimmer-1.5-30B`). The engine does not
  bundle a tokenizer.
- Verify widths captured: 1, 16, 32, 64, 128; commit graphs: 1..16, 32, 64, 128.
  Any other accepted count falls back to a direct (non-graph) commit.

---

## Engine CLI

```
glimmer_fast_iq --model TARGET.gguf|EXL3_DIR [--format auto|gguf|exl3]
                [--dflash DFLASH.gguf]
                [--mode nospec|dflash2|hybrid|hybrid-both]
                [--ids CSV | --ids-file FILE]
                [--max-new N] [--max-seq N] [--stop-ids CSV]
                [--max-verify-t 128] [--pl-boost-ctx 17] [--pl-boost-avail 256]
                [--dump-logits FILE] [--quiet]
```

- `--mode hybrid-both` runs `nospec`, `dflash2`, `hybrid` on each prompt in
  separate fresh state and prints:
  - `=== PROMPT_IDX i`
  - `[NOSPEC] ... tokens | ... tok/s | avg_accept=... | prefill=...`
  - `[DFLASH2] ...`
  - `[HYBRID] ...`
  - `[PARITY] m/n exact match (0-DIFF PASS|DIFF)`
  - `ALL_NOSPEC_IDS:`, `ALL_DFLASH2_IDS:`, `ALL_HYBRID_IDS:`
- `--dump-logits FILE` writes raw little-endian `float32[202048]` of the
  last-prompt-token logits after `logit_scale=0.19611613513818404` and
  `softcap=20.0` (single prompt only).
- Greedy only in Phase 1 (no sampling flags).

---

## Model/GGUF notes verified against real files

- Target GGUF `muse-glimmer` metadata: `block_count=52`,
  `embedding_length=6656`, `feed_forward_length=19968`, `head_count=32`,
  `head_count_kv=2`, `key/value_length=128`, `rope.freq_base=500000`,
  `layer_norm_rms_epsilon=1e-5`, `sliding_window=2048`,
  `final_logit_softcapping=20`, `logit_scale=0.1961161345243454`,
  `sliding_window_pattern=[T,T,T,F,...]` length 52 (F at 3,7,...).
- Target tensor naming (14 per layer + 3 global): `attn_gate`, `attn_k`,
  `attn_k_norm`, `attn_norm`, `attn_output`, `attn_q`, `attn_q_norm`,
  `attn_v`, `ffn_down`, `ffn_gate`, `ffn_norm`, `ffn_up`,
  `post_attention_norm`, `post_ffw_norm`; global `output.weight`,
  `output_norm.weight`, `token_embd.weight`.
- Drafter GGUF `dflash` metadata: `block_count=5`, `embedding_length=6656`,
  `feed_forward_length=19968`, `head_count=32`, `head_count_kv=8`,
  `block_size=16`, `conv_kernel_size=2`, `conv_group_size=16`,
  `selector_rank=256`, `selector_top_k=16`, `attention.causal=0`,
  `target_layers=[2,14,26,38,50]`, `sliding_window=2048`.
- Drafter tensor naming (81 tensors): `enc.output_norm.weight`, `fc.weight`,
  `output_norm.weight`, `selector_hidden.weight`,
  `selector_predecessor.weight`, `selector_successor.weight`; per layer
  `attn_conv_base`, `attn_conv_proj.weight`, `attn_k.weight`,
  `attn_k_norm.weight`, `attn_norm.weight`, `attn_output.weight`,
  `attn_q.weight`, `attn_q_norm.weight`, `attn_v.weight`, `ffn_conv_base`,
  `ffn_conv_proj.weight`, `ffn_down.weight`, `ffn_gate.weight`,
  `ffn_norm.weight`, `ffn_up.weight`.
- Target weights are copied to GPU as-is except target `attn_q.weight` /
  `attn_k.weight` rows, which are permuted per head to undo GGUF's interleaved
  RoPE layout of the 128 output rows; quantization block contents are moved
  verbatim.

---

## License / attribution

Apache-2.0 (see `LICENSE`), matching `qwen4_fast`.
GGML quant block layouts and I-quant codebook tables follow
[ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) (MIT, Copyright
(c) 2023-2026 The ggml authors) and were copied/adapted from the reference
`qwen4_fast` checkout (`csrc/ggml_iq_common.cuh`, `csrc/ggml_iq_tables.cuh`,
`csrc/sam_lookup_iq.hpp`).
Muse-Glimmer model definitions were checked against Hugging Face
`transformers` `modeling_muse_glimmer.py` and llama.cpp `muse-glimmer.cpp` /
`dflash2.cpp` / `conversion/muse_glimmer.py`.
