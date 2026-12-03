# CrispASR MOSS Optimization Report — Pascal (`sm_61`) Analysis & Roadmap

**Date:** 2026-12-03  
**Baseline Checkout:** `/home/anon/git/CrispASR` @ `8d3b6aa39` (v0.8.53, 100 commits behind `origin/main`; `ggml` submodule `CrispStrobe/ggml` @ `1b972bb7`)  
**Target Workload:** `moss-diarize` (`models/moss/moss-transcribe-diarize-0.9b-f16.gguf`, 1.7 GB) via `yt_moss_queue.sh`  
**Target Hardware:** NVIDIA GeForce GTX 1080 Ti (Pascal `sm_61`, 11 GiB GDDR5X @ 484 GB/s) + Intel Core i7-6700K (4C/8T Skylake, AVX2/FMA, 15 GiB RAM)

---

## Executive Summary & Verdict: Massive Headroom — Dedicated Fork Warranted

CrispASR's `moss-diarize` runtime is **nowhere near saturated** on Pascal (`sm_61`). Our profiling and quantization benchmarks show **an order-of-magnitude (5×–120×) optimization headroom**, split cleanly between configuration/quantization changes available today and deeper architectural fixes in the MOSS backend and `ggml-cuda`:

1. **Production queue bottleneck (`--beam-size 4`):** `moss_transcribe_diarize.cpp:1412-1433` uses `core_beam_decode::run_with_probs`, which performs **O(B × T²) full-suffix KV replay** from `prompt_len` on every generated token (`src/core/beam_decode.h:18-24`) instead of batched or branched per-beam KV decoding. On real YouTube audio in `yt-transcripts/`, switching from greedy to `--beam-size 4` dropped throughput from **~6.8×–7.8× realtime** to **0.33×–0.34× realtime** (a **~21× slowdown**: 68.5 min audio took 3h 25m).
2. **Greedy decode overhead (~88% wasted per token):** Even at `--beam-size 1`, a 60s YouTube clip decodes at **15.00 ms/token** in F16 (`66.7 tok/s`) and **12.33 ms/token** in Pascal-mixed Q4_K (`81.1 tok/s`). Comparing those two steps isolates the actual weight-read matmul time of Q4_K LLM decode to **~1.4 ms/token** (theoretical 484 GB/s floor ~0.85 ms/token). The remaining **~10.9 ms/token (~88%)** is pure host/framework overhead: rebuilding the 28-layer `ggml_cgraph` from scratch on every token, resetting and re-planning `ggml_backend_sched`, disabling CUDA graphs for `cc < 700` (`ggml/src/ggml-cuda/ggml-cuda.cu:4574`), 112 full-KV GPU copies per step from `GQA_MANUAL_CONT` (`src/moss_transcribe_diarize.cpp:935`), per-token PCIe roundtrips for embedding/logits, and non-fused QKV/SwiGLU launches.
3. **Quantization & build-flag gaps:** `crispasr-quantize` guards (`examples/crispasr-quantize/main.cpp:995-996`) freeze the entire 24-layer Whisper encoder (`enc.*`) and tied `token_embd.weight` (`151,936 × 1024` = **311 MB**, larger than all 28 Q4_K LLM layers combined!) in F16. On Pascal (`sm_61`), where FP16 runs at 1:64 rate (~0.18 TFLOPS) and Tensor Cores do not exist, F16 weights force F16→F32 dequant + `cublasSgemm`, bypassing Pascal's **45 TOPS INT8 `__dp4a` MMQ/MMVQ** path. Meanwhile, the Conda C++ toolchain injects `-march=nocona` and `CMakeCache.txt` disables BLAS, leaving the CPU Whisper mel frontend without AVX2/FMA or CBLAS.

**Target after optimization on GTX 1080 Ti:**
- **Greedy (`beam=1`):** `6.2× RT` → **30×–50× RT** (**5×–8×** faster end-to-end)
- **Beam (`beam=4`):** `0.33× RT` → **20×–40× RT** (**60×–120×** faster end-to-end)

---

## Hardware & Current Build Profile

| Component | Measured / Configured Value | Optimization Implication for MOSS |
|---|---|---|
| **GPU** | GTX 1080 Ti (`sm_61`, 28 SMs, 3584 cores, 11162 MiB VRAM) | 484 GB/s GDDR5X; ~11.3 TFLOPS FP32; ~45 TOPS INT8 `__dp4a`; 1:64 FP16 (~0.18 TFLOPS); no Tensor Cores (`fast_fp16_hardware_available(610) == false`) |
| **CUDA Toolkit / Driver** | Driver `580.196.07` (CUDA 13.0), `nvcc` 13.5 (`V13.5.37`) | Built with `-DCMAKE_CUDA_ARCHITECTURES=61`, `GGML_CUDA_FA=ON`, `GGML_CUDA_GRAPHS=ON`, `GGML_CUDA_COMPRESSION_MODE=size` |
| **CPU** | Intel i7-6700K (4C / 8T, Skylake: AVX2, FMA, F16C) | Conda wrapper sets `-march=nocona -mtune=haswell` in `build/compile_commands.json`, disabling AVX2/FMA in `src/core/mel.cpp` & `src/moss_transcribe_diarize.cpp` |
| **BLAS** | `CMAKE_DISABLE_FIND_PACKAGE_BLAS=ON`, `CRISPASR_CPU_BLAS=OFF`, `GGML_BLAS=OFF` | Mel filterbank projection (`src/core/mel.cpp:333`) runs single-threaded scalar loop instead of `cblas_sgemm` |
| **Model Geometry** | `moss-transcribe-diarize-0.9b-f16.gguf` (1.7 GB) | Encoder: 24L Whisper (`d=1024`, 16H, `hd=64`, `ffn=4096`, `80` mels); Adaptor: `4096→1024→1024`; LM: 28L Qwen3 (`d=1024`, 16Q/8KV, `hd=128`, `ff=3072`, `vocab=151936` tied) |

---

## Measured Baselines & Bottleneck Decomposition

### 1. Real YouTube Queue History (`yt-transcripts/` Timestamps)

| Recording | Audio Duration | Settings | Measured Wall Time | Effective Speed |
|---|---:|---|---:|---:|
| `LIVE_-_MeidasTouch_... [uqteoiMu8r0].wav` | ~82.6 min | Pre-beam-4 (greedy) | 10m 34s | **~7.8× RT** |
| `THE_NVIDIA_AI_GPU_BLACK_MARKET_... [1H3xQaf7BFI].wav` | ~209.4 min | Pre-beam-4 (greedy) | 30m 40s | **~6.8× RT** |
| `RATS_ON_A_SINKING_SHIP [vPQMqCoLOKQ].wav` | ~9.3 min | `--beam-size 4` | 27m 08s | **0.34× RT** |
| `ZOHRAN_CALLED_TRUMP_... [rCUR3AOk2EE].wav` | ~21.7 min | `--beam-size 4` | 63m 27s | **0.34× RT** |
| `Kat_Tenbarge_... [PYg7_hJvaZo].wav` | ~68.5 min | `--beam-size 4` | 205m 39s (3h 25m) | **0.33× RT** |

### 2. Controlled Benchmarks (`samples/jfk.wav` 11.0 s & `clip60.wav` 60.0 s)

`clip60.wav` is the first 60.0 s of `yt-transcripts/Jensen_Huang_just_pulled_out_of_Nvidia... [SOwUWPtXQ9I].wav`. All benchmarks run on GTX 1080 Ti (`--gpu-backend cuda -l en`).

| Case | Audio | Model (Size) | Beam / Chunk / Overlap | Encoder (ms) | Total Backend (s) | Wall (s) | Speed | Notes |
|---|---|---|---|---:|---:|---:|---:|---|
| `jfk_f16_b1` | 11.0 s | F16 (1.7 GB) | `b=1`, `ck=60`, `ov=4` | 391.1 | 1.18 s | 1.82 s | **9.3× RT** | 70 tokens |
| `jfk_f16_b4` | 11.0 s | F16 (1.7 GB) | `b=4`, `ck=60`, `ov=4` | 355.5–360.0 | 8.00–8.41 s | 8.59–9.03 s | **1.3–1.4× RT** | ~7× slower at just 70 tokens |
| `jfk_q8_pascal_b4` | 11.0 s | `q8_pascal` (936 MB) | `b=4`, `ck=60`, `ov=4` | 312.8 | 4.88 s | 5.46 s | **2.3× RT** | **1.72×** faster vs F16 (74 tokens) |
| `jfk_q4k_pascal_b4` | 11.0 s | `q4k_pascal` (726 MB) | `b=4`, `ck=60`, `ov=4` | 314.5 | 5.01 s | 5.55 s | **2.2× RT** | **1.68×** faster vs F16 (74 tokens) |
| `clip60_f16_ov4_b1` | 60.0 s | F16 (1.7 GB) | `b=1`, `ck=60`, `ov=4` | 1030.1 + 329.0 | 9.67 s | 10.28 s | **6.2× RT** | `ov=4` triggers 3rd 30s enc pass (`3004 enc`) |
| `clip60_f16_ov0_b1` | 60.0 s | F16 (1.7 GB) | `b=1`, `ck=60`, `ov=0` | 690.8 + 330.2 | 8.96 s | 9.58 s | **6.7× RT** | Chunk 0: 512 tok, **15.00 ms/tok** decode |
| `clip60_q8_ov0_b1` | 60.0 s | `q8_0` default (1.4 GB) | `b=1`, `ck=60`, `ov=0` | 713.3 + 362.1 | 8.27 s | 8.91 s | **7.3× RT** | Chunk 0: 512 tok (**13.62 ms/tok**), **0-byte diff vs F16** |
| `clip60_q8p_ov0_b1` | 60.0 s | `q8_pascal` (936 MB) | `b=1`, `ck=60`, `ov=0` | 611.5 + 288.7 | 7.79 s | 8.41 s | **7.7× RT** | Chunk 0: 512 tok (**13.06 ms/tok**), **0-byte diff vs F16** |
| `clip60_q4k_ov0_b1` | 60.0 s | `q4_k` default (1.2 GB) | `b=1`, `ck=60`, `ov=0` | 702.8 + 336.0 | 7.38 s | 8.00 s | **8.1× RT** | Chunk 0: 485 tok (**12.67 ms/tok**) |
| `clip60_q4kp_ov0_b1` | 60.0 s | `q4k_pascal` (726 MB) | `b=1`, `ck=60`, `ov=0` | 622.1 + 295.1 | 7.58 s | 8.14 s | **7.9× RT** | Chunk 0: 524 tok (**12.33 ms/tok = 81.1 tok/s**), improved "Jensen Huang" |

### 3. Measured Anti-Patterns (Do **NOT** Enable on Unpatched Code)

Tested on `clip60.wav` (`F16`, `b=1`, `--chunk-seconds 60 --chunk-overlap 4`):

| Flag Tested | Total Backend (s) | Wall (s) | Slowdown vs Baseline (`9.67 s` / `10.28 s`) | Root Cause |
|---|---:|---:|---:|---|
| `CRISPASR_KV_QUANT=q8_0` | 19.46 s | 20.07 s | **2.01× slower** | `core_attn::kv_self_attn` casts `Q8_0→F32`, repeats F32 across GQA heads, and FA casts F32→F16 (`src/core/attention.h:929-945`) |
| `CRISPASR_KV_QUANT=f32` | 12.61 s | 13.22 s | **1.30× slower** | Doubles KV bandwidth + forces F32→F16 conversion inside Flash Attention |
| `CRISPASR_CORE_ATTN_EAGER_F32=1` | 11.00 s | 11.62 s | **1.14× slower** | Unfused `QK^T → softmax → V` materializes attention matrix on Pascal |
| `CRISPASR_MOSS_DIARIZE_ENC_MANUAL=1` | 9.96 s | 10.59 s | enc `1208 ms` vs `1030 ms` (**1.17× slower**) | Disables `ggml_flash_attn_ext` in encoder |

### 4. Bandwidth-Floor Proof of Remaining Headroom

On `clip60.wav` chunk 0 (512 generated tokens):
- `F16` LLM weights + tied `lm_head` read per token ≈ **1.20 GB** → decode **15.00 ms/tok**.
- `q4k_pascal` LLM weights + `q8_0` tied `lm_head` read per token ≈ **0.41 GB** → decode **12.33 ms/tok**.
- Removing **~790 MB** of weight traffic saved **2.67 ms/tok**, yielding an effective weight-read rate of **~296 GB/s** (~61% of 484 GB/s GDDR5X peak).
- At 296 GB/s, the entire 410 MB `q4k_pascal` weight read takes only **~1.4 ms/tok** (and **0.85 ms/tok** at 484 GB/s peak).
- Therefore **~10.9 ms/tok (~88% of greedy decode time)** is **non-weight overhead** (per-token `ggml_cgraph` rebuild, `ggml_backend_sched_reset/alloc`, CPU kernel-launch latency without CUDA Graphs, `GQA_MANUAL_CONT` KV copies, and synchronous PCIe embedding/logits transfers).

---

## Part 1 — Optimizations Without Changing Backend Code (Immediate Wins)

### 1.1 Decode Strategy in `yt_moss_queue.sh` (~10×–21× Immediate Speedup)
- **Biggest immediate win:** `core_beam_decode::run_with_probs` replays the full generated suffix on every step (`O(B × T²)`). Dropping `--beam-size 4` to **`--beam-size 1`** recovers the **~21×** speed loss observed in `yt-transcripts/` immediately (from `0.34× RT` back to `6.2×–8.1× RT`).
- If beam search is desired before batched beam decode lands in the fork, use **`--beam-size 2 --chunk-seconds 28 --chunk-overlap 2`**: halving chunk length reduces $T^2$ replay work by ~4× and halves beams.

### 1.2 Pascal `__dp4a` Mixed Quantization (`crispasr-quantize --tensor-type`)
`examples/crispasr-quantize/main.cpp:995-996` skips all `enc.*`, `adaptor.*`, and `token_embd.weight` tensors for `moss_transcribe_diarize`. Because `lm_head_w` is tied to `token_embd.weight` (`src/moss_transcribe_diarize.cpp:379-381`, shape `1024 × 151936` = 311 MB in F16), **both** the 24-layer encoder and the huge `lm_head` projection stay in F16 and fall back to F16→F32 `cublasSgemm` on Pascal.

Using `--tensor-type` (which overrides the built-in arch guards without modifying any code) forces `enc.blk.*` and `token_embd.weight` to `q8_0` so Pascal executes INT8 `__dp4a` MMQ/MMVQ everywhere (`ggml/src/ggml-cuda/mmq.cu:385-387`):

```bash
# Lossless-grade Pascal profile (936 MB, 0-byte transcript diff vs F16 on clip60, 1.72x faster on beam=4)
./build/bin/crispasr-quantize \
  models/moss/moss-transcribe-diarize-0.9b-f16.gguf \
  models/moss/moss-diarize-q8_pascal.gguf q8_0 \
  --tensor-type '^enc\.blk\..*\.(attn_q|attn_k|attn_v|attn_out|ffn_up|ffn_down)\.weight$=q8_0' \
  --tensor-type '^token_embd\.weight$=q8_0'

# High-throughput Pascal profile (726 MB, 2.35x smaller than F16, faster decode & encoder)
./build/bin/crispasr-quantize \
  models/moss/moss-transcribe-diarize-0.9b-f16.gguf \
  models/moss/moss-diarize-q4k_pascal.gguf q4_k \
  --tensor-type '^enc\.blk\..*\.(attn_q|attn_k|attn_v|attn_out|ffn_up|ffn_down)\.weight$=q8_0' \
  --tensor-type '^token_embd\.weight$=q8_0'
```
*(Keep `enc.conv1/conv2`, `enc.pos_embed`, `adaptor.*`, and all norms/biases in F16/F32.)*

### 1.3 Align CLI Chunk + Overlap to Whisper's 30 s Encoder Grid
`examples/cli/crispasr_run.cpp:1770-1775` extends every non-edge chunk by `±chunk_overlap_seconds`. With `--chunk-seconds 60 --chunk-overlap 4`, chunk 0 becomes **64 s** (interior chunks **68 s**), spilling past `2 × 30 s = 60 s` into a **3rd 30 s encoder pass** (`3004 enc` frames instead of `2920`, raising encoder time from **690.8 ms → 1030.1 ms**, **+49%**).
- **Fix:** Use **`--chunk-seconds 52 --chunk-overlap 4`** (interior slice `52 + 2×4 = 60.0 s`, fits inside exactly 2 × 30 s encoder windows) or **`--chunk-seconds 56 --chunk-overlap 2`** (fits 60.0 s with tighter overlap).
- Note: `moss-diarize` is currently **not** in `backend_allows_chunk_context` blocklist (`examples/cli/crispasr_chunk_context_gate.h:60-61`), unlike `moss-transcribe` (#218). Worth auditing `--chunk-overlap 2` vs `4` with `--lcs-dedup on` to ensure no boundary repetition.

### 1.4 CMake / Compiler Rebuild Flags (Zero Code Edits)
Current `build/CMakeCache.txt` & `build/compile_commands.json` leave significant CPU/startup performance on the table:
1. **Override Conda's `-march=nocona`:** Conda sets `CXXFLAGS` with `-march=nocona -mtune=haswell`, which forces SSE3-only codegen in `src/core/mel.cpp` and `src/moss_transcribe_diarize.cpp`. Pass `-DCMAKE_CXX_FLAGS="-march=native -mavx2 -mfma -O3"` and `-DCMAKE_C_FLAGS="-march=native -mavx2 -mfma -O3"`.
2. **Enable OpenBLAS for Mel Projection:** Current build sets `CMAKE_DISABLE_FIND_PACKAGE_BLAS=ON` and `CRISPASR_CPU_BLAS=OFF`. Removing those and installing/linking OpenBLAS enables `cblas_sgemm` in `src/core/mel.cpp:333` (`HAVE_BLAS`), accelerating the 39 ms/chunk single-threaded scalar mel projection.
3. **Skip CUDA PTX JIT & Speed Up Binary Load:** Build with `-DCMAKE_CUDA_ARCHITECTURES=61-real -DGGML_CUDA_COMPRESSION_MODE=speed` (currently `size`).

### 1.5 Pipeline `yt_moss_queue.sh` & Use Persistent Model Loading (`crispasr-server`)
- **Overlap `yt-dlp`/`ffmpeg` with GPU inference:** In `yt_moss_queue.sh:34-84`, downloading and FFmpeg-resampling run sequentially before each GPU run. Prefetching/converting URL `i+1` in a background subshell while `crispasr` transcribes URL `i` eliminates all I/O + decode idle gaps.
- **Persistent model via `crispasr-server`:** Every `crispasr` invocation pays ~0.6–0.8 s cold CUDA context + GGUF load + model upload (`WALL_MS - backend_total ≈ 600–645 ms`). `examples/server/server.cpp` supports `moss-diarize` and `response_format=srt` (`server.cpp:40,1066`). Keeping one warm server running across a multi-video queue removes repeated model loads.

---

## Part 2 — Strong Code Optimization Candidates (Pascal-Optimized MOSS Fork)

Ranked by measured impact-to-effort ROI on GTX 1080 Ti (`sm_61`).

### [P0] 1. Batched Beam Search (`B=4` in 1 Pass) + Per-Beam KV Slots
- **Files:** `src/moss_transcribe_diarize.cpp:1412-1433` (and siblings `src/moss_transcribe.cpp:1415`, `src/moss_audio.cpp:2148`); reference `src/hojo_asr.cpp:1667-1760` and `src/core/beam_decode.h:580`.
- **Current bottleneck:** `core_beam_decode::run_with_probs` calls `replay()` for every active beam with the **entire** generated token array `[0..t]` at every step `t`, costing $\sum_{t=1}^{T} B \cdot t \approx \frac{1}{2} B T^2$ token forwards plus full `embed_tokens` + logits transfers. For 500 tokens at `B=4`, that is **~500,000 token-forwards** instead of 500!
- **Optimization (2 stages):**
  - **Stage A (Immediate, small diff):** Allocate `B` KV tensors (or `kv_snapshot_pool` on device via `ggml_backend_buffer_copy_tensor`) and switch to single-token `O(B × T)` decode (500 × 4 = 2,000 forwards instead of 500,000 — **>20×–40× speedup** on 60s chunks).
  - **Stage B (True Pascal Batched Beam):** Pack all `B=4` active beams into a **single batched forward** (`n_tokens = B = 4`, batch dimension `ne11 = 4 <= MMVQ_MAX_BATCH_SIZE = 8`). On bandwidth-bound Pascal, `mmvq` (`ne11 <= 8`) reads the 0.41–1.2 GB LLM weights **once** from GDDR5X for all 4 beams simultaneously! Combined with per-beam KV pointer/index selection in attention, **`beam=4` runs at ~80%–90% of `beam=1` throughput**.

### [P0] 2. Cached `Lk`-Bucketed Step Graph (`core_step_cache`) + Enable CUDA Graphs on Pascal (`sm_61`)
- **Files:** `src/moss_transcribe_diarize.cpp:895-968, 1136-1188`; `src/core/step_graph_cache.h`; `ggml/src/ggml-cuda/ggml-cuda.cu:4570-4584`.
- **Current bottleneck:** `moss_diarize_run_llm_kv` rebuilds a ~450-node `ggml_cgraph` from scratch on every token and calls `ggml_backend_sched_reset` + `ggml_backend_sched_alloc_graph`. Worse, `ggml/src/ggml-cuda/ggml-cuda.cu:4574` unconditionally disables CUDA graphs for `cc < GGML_CUDA_CC_VOLTA` (`700`), forcing Pascal (`610`) to issue ~500 individual CPU CUDA kernel launches per token (`~10.9 ms/tok` overhead!).
- **Optimization:**
  1. Wire `core_step_cache::Cache` into `moss_diarize_run_llm_kv` using `kv_indices = positions` (`src/core/attention.h:689-696`) and `fixed_kv_len = Lk`, bypassing `ggml_backend_sched` via `ggml_gallocr`.
  2. **Crucial Pascal bucket rule:** Pad `Lk` to multiples of **`FATTN_KQ_STRIDE = 256`** (or smaller aligned buckets if using tile FA). Inspecting `ggml/src/ggml-cuda/fattn.cu:652` shows `can_use_vector_kernel` requires `K->ne[1] % FATTN_KQ_STRIDE == 0` (`256`)! Right now, dynamic `Lk = n_past + 1` misses the fast `fattn-vec` kernel on **255 out of every 256 tokens** and falls back to `BEST_FATTN_KERNEL_TILE`! Padding `Lk` to multiples of 256 (with `-inf` causal mask on unused slots, `core_step_cache::fill_decode_mask`) keeps graph topology fixed across 256 steps **and** activates `fattn-vec` on every decode step.
  3. **Enable CUDA Graphs on `sm_61` in `ggml` fork:** In `ggml/src/ggml-cuda/ggml-cuda.cu:4574`, allow `cc >= GGML_CUDA_CC_DP4A` (`610`, gated behind an env flag or Pascal branch, checking `ggml_cuda_graph_check_compability` and stream-capture safety on Pascal). On `sm_61` + CUDA 13.0 driver, CUDA Graph capture/launch replaces ~500 CPU kernel launches per token with a single `cudaGraphLaunch` (~5–15 µs).
- **Expected gain:** Cuts per-token overhead from ~10.9 ms/tok down toward ~0.5–1.5 ms/tok (**4×–6× greedy decode speedup**, pushing `q4k_pascal` from ~81 tok/s toward **300–450+ tok/s**).

### [P0] 3. Switch `GQA_MANUAL_CONT` → `GQA_NATIVE` & Enable Direct Quantized KV Reads
- **Files:** `src/moss_transcribe_diarize.cpp:935` (also `src/moss_transcribe.cpp:1005`, `src/moss_audio.cpp:1399`), `src/core/attention.h:929-945`, `ggml/src/ggml-cuda/fattn.cu:652-759`.
- **Current bottleneck:** Qwen3-0.6B uses GQA (`16` Q heads / `8` KV heads, `grp = 2`, `hd = 128`). Setting `gqa_mode = GQA_MANUAL_CONT` (`src/moss_transcribe_diarize.cpp:935`) executes `ggml_cont(k_layer_view)`, `ggml_cont(v_layer_view)`, `ggml_repeat_4d` (doubling K/V heads 8→16), and `ggml_cont` again — **4 extra full-history GPU copies × 28 layers = 112 KV copy kernels per token**, plus 2× attention memory bandwidth. It also blocks `Q8_0`/`Q4_0` KV from feeding `fattn-vec` directly (causing the 2.01× slowdown measured with `CRISPASR_KV_QUANT=q8_0`).
- **Optimization:**
  - Switch to `core_attn::GQA_NATIVE` and verify `fattn-tile` / `fattn-vec` GQA behavior on `sm_61` (and ensure `causal_mask != nullptr` when `fattn-vec` / GQA opt requires it, or disable the unnecessary `ggml_cont` on `Kfull`/`Vfull` when contiguous).
  - For quantized KV (`Q8_0`/`Q4_0`), skip `ggml_cast(..., F32)` in `src/core/attention.h:927-930` when `kv_k`/`kv_v` live on CUDA and `GGML_CUDA_FA_Q8_0_Q8_0` / `Q4_0` is compiled in (`build/compile_commands.json` confirms both `Q8_0_Q8_0=1` and `Q4_0_Q4_0=1` are already compiled in!).

### [P1] 4. In-Graph Token Embedding (`ggml_get_rows`) & In-Graph Argmax / GPU Top-K
- **Files:** `src/moss_transcribe_diarize.cpp:1084-1102, 1362-1378, 1440-1478`.
- **Current bottleneck:**
  - Every decode step calls `moss_diarize_embed_tokens(ctx, &best_id, 1)` (`lines 1089-1102`), which downloads 1 row of `embed_w` from VRAM to host (`ggml_backend_tensor_get` = blocking GPU sync!), dequantizes on CPU, and uploads `1024 × float` back to GPU in `moss_diarize_run_llm_kv`.
  - Every step also downloads `151,936 × 4 = 607.7 KB` of `logits` from VRAM to host and scans 151,936 floats with `std::isfinite` on CPU (`lines 1451-1455`). Over 512 tokens, that is **311 MB of synchronous D2H copies** and 512 CPU scans.
- **Optimization:**
  - Feed `token_ids` (I32) directly into the LLM graph (`ggml_get_rows(ctx0, llm.embed_w, token_ids)`) for decode (`n_tokens = 1` or `B`) and scatter audio embeddings on GPU during prefill.
  - For greedy (`beam=1`), append `ggml_argmax(ctx0, logits)` in-graph and read back a **4-byte `int32_t`** (matching `ggml_cuda_argmax` already in `ggml-cuda.cu:2185`). For beam search, run top-K (`K = 2B`) selection on GPU before D2H copy.
  - Note: this eliminates a second sync point per token and makes a single CUDA Graph cover `embed → 28L → lm_head → argmax`.

### [P1] 5. Load-Time Fused QKV & Fused Gate+Up SwiGLU (`ggml_swiglu_split`)
- **Files:** `src/moss_transcribe_diarize.cpp:616-618, 946, 954`, `src/core/ffn.h:39-65`, `src/core/attention.h:736-760`, `ggml/src/ggml-cuda/ggml-cuda.cu:1858-1885`.
- **Current state:** Encoder runs 3 separate matmuls (`Q, K, V`) × 24 layers = 72 launches; LLM runs 3 separate (`Q, K, V`) + 2 separate (`gate, up`) × 28 layers = 140 launches.
- **Optimization:**
  - At model load (or via converter), concatenate `gate_w + up_w` and `q_w + k_w + v_w` along rows (note `core_ffn::swiglu_fused_gate_up` and `core_attn::kv_self_attn(..., qkv_w)` already exist!).
  - Even better: check `ggml_cuda_should_fuse_mul_mat` / `ggml_cuda_should_fuse_mul_mat_vec_q` (`ggml/src/ggml-cuda/ggml-cuda.cu:1872`): `if (cc <= GGML_CUDA_CC_PASCAL) return false;` — wait: **`GGML_CUDA_CC_PASCAL` is `600`, while GTX 1080 Ti is `610` (`sm_61`), so `cc <= 600` is FALSE and `sm_61` already allows fused `mmvq` gate+up+SwiGLU!** Enabling `qkv_w` + fused `gate_up` eliminates ~104 matmul dispatches per forward and saves shared activation reads (`x` read once instead of 2–3×).

### [P1] 6. Replace Recursive Mixed-Radix CPU FFT in `moss_diarize_compute_mel` (231 ms → <5 ms)
- **Files:** `src/moss_transcribe_diarize.cpp:417-517`, `src/core/fft.h`, `src/core/mel.cpp`.
- **Measured cost:** `CRISPASR_MEL_TIMING=1` measured **230.6 ms** per 60s clip (**33.4%** of the entire 694 ms encoder stage!) for 2 × 3001-frame Whisper mels:
  - STFT: `81.1 ms + 72.3 ms` across 8 threads because `moss_diarize_fft` (`lines 430-459`) does `4` heap-allocated `std::vector<float>`s per recursion level and hits $N=25$ (`400 = 16 × 25`) in an $O(N^2)$ `moss_diarize_dft` computing `std::cos`/`std::sin` inside the inner `25 × 25` loop!
  - Mel projection: `38.3 ms + 38.9 ms` single-threaded scalar loop without BLAS.
- **Optimization:**
  - Precompute twiddle tables for fixed `N=400` (`16 × 25` Winograd/Cooley-Tukey or Bluestein / Stockham plan with zero heap allocations) or use **cuFFT (`cufftPlanMany`) + GPU mel filterbank GEMM** directly on GTX 1080 Ti (processing 3001 frames on GPU takes **<2 ms** total).
  - Verify bit/cosine parity (`>= 0.99999`) against `moss_diarize_compute_mel` since Whisper mel uses `double` accumulator in `core_mel` (`MatmulPrecision::Double` default? Check `core_mel::Params` defaults).

### [P2] 7. GPU-Resident Encoder→Adaptor→Prefill + Encoder Graph Reuse + Trim Unnecessary Copies
- **Files:** `src/moss_transcribe_diarize.cpp:527-890, 1311-1406`.
- **Observations:**
  - `conv_stem_out` (`lines 594-597`) is unconditionally marked `ggml_set_output(conv_out_snap)` with an extra `ggml_cont` on every encoder run even outside `crispasr-diff`.
  - Encoder `Q, K, V` (`lines 623-625`) allocate `ggml_cont(ggml_permute(...))` × 3 × 24 layers = 72 extra copies before `ggml_flash_attn_ext`.
  - `moss_diarize_run_encoder` rebuilds the identical `T_mel = 3000` encoder graph from scratch for every 30s chunk (`lines 665-716`), then copies `(552..3004) × 1024` floats GPU→CPU→GPU into `moss_diarize_run_adaptor`, then copies `adaptor_output` GPU→CPU, scatters into `text_embeds` on CPU, and uploads `text_embeds` back to GPU for prefill!
  - Short trailing chunks (e.g., 1.7 s tail in `clip60.wav`, `84 enc` frames) are padded to a full **30 s (3000 mel frames)** and run through 24 encoder layers (`330 ms`), even when `moss-audio` (#569) already proved real-length encoding works on Whisper-style encoders — worth testing parity on `moss-diarize` tails (note `moss-diarize` Whisper pos_embed may need careful verification on variable `T_mel` vs 30s training distribution).

### [P2] 8. Pascal-Specific `ggml-cuda` & `crispasr-quantize` Tuning
- **Native `moss_transcribe_diarize` Pascal profile in `examples/crispasr-quantize/main.cpp`:** Add an `--imatrix` / Pascal preset (`--pascal-mixed` or default `q8_0` for `enc.blk.*` + `token_embd.weight` when targeting `sm_61`), eliminating the manual `--tensor-type` flags.
- **`mmvq` / `mmq` / `fattn-vec` tuning for GTX 1080 Ti (`sm_61`):**
  - Benchmark `MMVQ` vs `MMQ` vs `cuBLAS` across `ne11 = 1..8` (especially `ne11 = 4` for batched beam=4!) for Qwen3-0.6B (`d=1024, ff=3072, vocab=151936`) and Whisper encoder (`d=1024, ffn=4096`).
  - Check `ggml/src/ggml-cuda/fattn-tile.cu` vs `fattn-vec.cu` occupancy on Pascal (28 SMs, 64K registers/SM, 96 KiB shared mem/SM) for `head_dim=64` (encoder) and `head_dim=128` (LLM).
  - Test `GGML_CUDA_FORCE_MMQ=1` on encoder (`ne11 = 1500`) after quantizing `enc.blk.*` to `q8_0` vs cuBLAS dequant+SGEMM.

---

## Part 3 — Fork Setup, Upstream Tracking & Phased Roadmap

### Repository Layout
- **Original working checkout (untouched):** `/home/anon/git/CrispASR` (`origin` = `CrispStrobe/CrispASR`)
- **New GitHub fork:** `https://github.com/Markon101/CrispASR-pascal-moss` (forked from `CrispStrobe/CrispASR`)
- **New local fork clone:** `/home/anon/git/CrispASR-pascal-moss`
  - `origin` → `https://github.com/Markon101/CrispASR-pascal-moss.git`
  - `upstream` → `https://github.com/CrispStrobe/CrispASR.git` (push disabled: `DISABLED`)
  - `main` → clean mirror of `upstream/main`
  - `pascal-moss-opt` → active development branch carrying `OPTIMIZATION_REPORT.md` and future MOSS/Pascal optimizations

### Routine Upstream Sync Workflow
```bash
cd /home/anon/git/CrispASR-pascal-moss
git fetch upstream
git checkout main
git merge --ff-only upstream/main
git push origin main

git checkout pascal-moss-opt
git merge main
git submodule update --init --recursive
```
*(Note: Phase 2 `ggml-cuda` changes such as `sm_61` CUDA Graphs will live on a parallel fork/branch of `CrispStrobe/ggml` referenced by `pascal-moss-opt`'s `.gitmodules`, keeping `src/moss_transcribe_diarize.cpp` edits cleanly isolated from `ggml` bumps.)*

### Phased Verification & A/B Plan
1. **Phase 0 (Zero code edits, immediate):** Switch `yt_moss_queue.sh` to `--chunk-seconds 52 --chunk-overlap 4`, quantize to `q8_pascal` / `q4k_pascal`, rebuild with `-march=native -mavx2 -mfma` + OpenBLAS + `61-real`.
2. **Phase 1 (`CrispASR-pascal-moss`, backend-only):** Implement `GQA_NATIVE`, `core_step_cache` (`Lk` aligned to 256), `B=4` batched/branched beam KV, in-graph `get_rows` + `argmax`, fused QKV/SwiGLU, and fast `N=400` FFT/cuFFT mel. Gate every step with `samples/jfk.wav`, `samples/multispeaker.wav`, and `clip60.wav` transcript + timing A/Bs (`CRISPASR_MOSS_DIARIZE_BENCH=1`).
3. **Phase 2 (`ggml` fork + `CrispASR-pascal-moss`):** Enable CUDA Graphs on `sm_61` (`cc >= 610`), native quantized KV `fattn-vec` on Pascal, and `ne11=4` `mmvq`/`mmq` tuning. Verify bit/WER parity against Phase 1 and F16 baseline.

---

## Part 4 — Measured Implementation Results (`CrispASR-pascal-moss`)

All optimizations were implemented on `Markon101/CrispASR-pascal-moss` (`pascal-moss-opt`) and `Markon101/ggml-pascal-moss` (`pascal-moss-opt`) and benchmarked across 47 controlled runs (`experiments/runs/exp00..exp05`, full tables in `experiments/RESULTS.md`) on the GTX 1080 Ti (`sm_61`, 484 GB/s GDDR5X) + Intel i7-6700K (4C/8T AVX2).

### 1. End-to-End Speedup Summary (Baseline `exp00` → Final Stage 3 `exp05_s3`)

| Workload | Quant | Beam | Baseline Backend (s) / RT | Stage 3 Backend (s) / RT | End-to-End Gain | Decode (ms/tok → tok/s) | Est. BW (GB/s) | GPU Util (mean/max) | Parity |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `clip60` (60.0 s) | `f16` | 1 | `8.33 s` (`7.20×`) | **`4.44 s` (`13.50×`)** | **1.88×** | `12.80 → 6.18` (**161.8 tok/s**) | `204.2 (42.2%)` | `88.1% / 100%` | **EXACT** |
| `clip60` (60.0 s) | `q8_pascal` | 1 | `7.24 s` (`8.30×`) | **`3.34 s` (`18.00×`)** | **2.17×** | `11.18 → 4.71` (**212.5 tok/s**) | `149.8 (31.0%)` | `85.6% / 99%` | **100.0%** |
| `clip60` (60.0 s) | `q4k_pascal` | 1 | `6.65 s` (`9.00×`) | **`2.87 s` (`20.90×`)** | **2.32×** | `10.32 → 4.05` (**247.2 tok/s**) | `120.5 (24.9%)` | `82.0% / 99%` | `98.56%`* |
| `clip60` (60.0 s) | `q4k_pascal` | 4 | *(~0.33× RT prod queue)* | **`4.20 s` (`14.30×`)** | **~43×** | `→ 6.15` (**162.6 tok/s ×4**) | `115.9 (23.9%)` | `87.8% / 99%` | `99.03%` |
| `jfk.wav` (11.0 s) | `f16` | 1 | `1.03 s` (`10.70×`) | **`0.70 s` (`15.60×`)** | **1.47×** | `10.06 → 6.05` (**165.3 tok/s**) | `200.9 (41.5%)` | `64.0% / 99%` | **EXACT** |
| `jfk.wav` (11.0 s) | `f16` | 4 | `7.68 s` (`1.40×`) | **`1.24 s` (`8.90×`)** | **6.19×** | `105.24 → 13.52` (**74.0 tok/s**) | `96.2 (19.9%)` | `73.2% / 99%` | **EXACT** |
| `jfk.wav` (11.0 s) | `q8_pascal` | 4 | `4.40 s` (`2.50×`) | **`0.59 s` (`18.60×`)** | **7.46×** | `59.17 → 5.50` (**181.7 tok/s**) | `135.1 (27.9%)` | `58.2% / 99%` | **EXACT** |
| `jfk.wav` (11.0 s) | `q4k_pascal` | 4 | `4.52 s` (`2.40×`) | **`0.62 s` (`17.70×`)** | **7.29×** | `60.81 → 5.83` (**171.7 tok/s**) | `90.4 (18.7%)` | `59.7% / 99%` | **EXACT** |
| `multispeaker` (31.5 s) | `f16` | 1 | `3.04 s` (`10.40×`) | **`1.83 s` (`17.20×`)** | **1.66×** | `11.49 → 6.05` (**165.2 tok/s**) | `207.1 (42.8%)` | `78.7% / 100%` | **EXACT** |

*\*`98.56%` on `clip60` `q4k_pascal` `b=1` is identical to the `exp00` baseline `q4k_pascal` transcript (quantization-only difference; 0-token drift from optimizations).*

### 2. Stage-by-Stage Attribution & Key Empirical Discoveries

1. **Stage 1a (`exp01`, backend graph/mel/beam):**
   - Zero-alloc `N=400` STFT FFT + OpenMP mel projection cut 60s mel time from **289 ms → 33–53 ms** (**6×–8× faster**).
   - `GQA_NATIVE`, `ggml_swiglu_split`, `kv_max_ctx` aligned to 256, cached `Lk%256` step graphs with in-graph `get_rows`/`argmax`, and persistent-slot batched beam search drove `clip60` `q4k_pascal` `b=1` from **96.9 → 219.8 tok/s** and `jfk` `q8_pascal` `b=4` from **16.9 → 87.3 tok/s**.
2. **Stage 1b (`exp02`, weight fusion & graph caching):**
   - Load-time LLM QKV weight fusion (`2048+1024+1024→4096`), cached `T_mel=3000` encoder graph, build-time `ggml_gallocr_alloc_graph`, and native CUDA quantized KV read path lifted `clip60` `q4k_pascal` `b=1` to **242.2 tok/s** (`20.4× RT`) and `clip60` `f16` `b=1` to **165.1 tok/s** (`13.7× RT`).
3. **Stage 2 & A/B Matrix (`exp03_cg` & `exp04_ab`, Pascal `ggml-cuda` realities):**
   - **CUDA Graphs on Pascal (`sm_61`):** Verified stream capture & replay with `GGML_CUDA_GRAPH_DEBUG=1` across all 8 cases, but measured **3.5%–6.5% slower** than direct dispatch (`exp03_cg` vs `exp02`). Adding `graph->uid = ggml_graph_next_uid()` in `ggml_gallocr_alloc_graph` cut per-step `node_props` `memcmp` overhead in half, yet Pascal graphs remained **~1.5% slower** (`2.91 s` vs `2.87 s`, `exp05_s3_clip60_q4kp_b1_cg`) because `sm_61` lacks Volta+'s hardware graph execution engine and pays per-bucket `cudaGraphInstantiate` latency. Upstream's `cc < GGML_CUDA_CC_VOLTA` guard is empirically validated; Pascal graphs are therefore kept opt-in via `GGML_CUDA_PASCAL_GRAPHS=1`.
   - **Fused MMVQ on Pascal (`GGML_CUDA_PASCAL_FUSE_MMVQ`):** Empirically quant-dependent on `sm_61` — **+5.7% faster** on low-register `Q8_0` (`4.90 → 4.64 ms/tok`, **215.7 tok/s**), but **-8.8% slower** on `Q4_K` (`4.11 → 4.51 ms/tok`) due to register spilling. Shipped as auto-enabled for `Q8_0` only on `sm_61` (`GGML_CUDA_PASCAL_FUSE_MMVQ=0|1` override).
   - **Native Quantized KV (`CRISPASR_KV_QUANT=q8_0`):** Improved from **19.46 s** (2.01× slower baseline) to **4.56 s** on `clip60` F16 (**4.27× faster**, only +4% vs F16 KV, saving **260 MiB VRAM**, `99.76%` parity).
4. **Stage 3 (`exp05_s3`, GPU Top-K beam & quant-aware FFN fusion):**
   - **In-graph GPU `soft_max` + `top_k` + `get_rows` for batched beam search (`B>1`):** Replaced the 2.43 MB/step D2H logits copy and 607,744 single-threaded CPU `std::exp()` calls with a 384-byte D2H copy + exact `logZ = logit[best_k] - log(prob[best_k])`. Doubled `beam=4` throughput (`jfk` `q8_pascal` `b=4`: **91.6 → 181.7 tok/s**, `18.6× RT`; `clip60` `q4k_pascal` `b=4`: **162.6 tok/s**, **14.3× RT**, lifting GPU utilization from `43% → 87.8%`).
   - **Quant-aware FFN fusion + zero-copy views + async H2D:** Sub-byte quants (`Q4_K`) use load-time fused `ffn_gate_up_w` + `ggml_swiglu` (**247.2 tok/s**, `20.9× RT`), `Q8_0` uses Pascal fused MMVQ (**212.5 tok/s**, `18.0× RT`), and `F16` keeps separate `gate`/`up` for `ggml-cuda`'s fused `mul_mat_vec_f + swiglu_split` (**161.8 tok/s**, `13.5× RT`, saving 352 MiB VRAM). Removing `ggml_cont` on strided decoder `Q/K` and CUDA encoder FA `Q/K/V` trimmed another 10–25 ms per chunk.

### 3. Production Recommendations for `yt_moss_queue.sh`
- **Best overall quality + speed:** `moss-diarize-q8_pascal.gguf` (`--chunk-seconds 52 --chunk-overlap 4`, `--beam-size 1` → **18.0× RT**, 100.0% parity; or `--beam-size 4` → **~14×–18× RT**, exact parity).
- **Maximum throughput:** `moss-diarize-q4k_pascal.gguf` (`--chunk-seconds 52 --chunk-overlap 4`, `--beam-size 1` → **20.9× RT**; `--beam-size 4` → **14.3× RT**, reducing a 68.5 min video from **3h 25m → ~4.8 min**).
