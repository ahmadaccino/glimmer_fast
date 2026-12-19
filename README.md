# glimmer_fast (initial scaffold)

Host-side scaffold for the Phase 1 Muse-Glimmer-1.5-30B `sm_89` CUDA IQ
speculative inference engine.

Included in this scaffold:
- `csrc/glimmer_format.hpp` — verified Muse-Glimmer-1.5-30B + DFlash-2 constants
- `csrc/layer_schedule.hpp` — 39 SWA/RoPE + 13 full-NoPE schedule, taps `[1,13,25,37,49]`
- `csrc/rope_layout.hpp` — GGUF interleaved -> rotate-half row permutation
- `csrc/sam_lookup.hpp` — SAM lookup + wide-window verify policy
- `csrc/gguf_loader.hpp` — pure C++17 GGUF v3 loader/validators
- `csrc/ggml_iq_common.cuh`, `csrc/ggml_iq_tables.cuh` — GGML quant kernels (13 types)
- `tests/test_glimmer_host.cpp` — host tests (435 checks, pass on macOS)
- `tools/bench_4090.py`, `tools/parity_check.py`, `tools/run_4090.sh`
- `scripts/check_spills.py`

The CUDA engine and full documentation are added in PR
`feat/phase1-glimmer-4090` -> `main`.
