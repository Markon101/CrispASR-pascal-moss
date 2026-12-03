# Pascal-MOSS Fork Instructions (`CrispASR-pascal-moss`)

This fork (`Markon101/CrispASR-pascal-moss`, active branch `pascal-moss-opt`) targets high-throughput `moss-diarize` / MOSS inference on NVIDIA Pascal (`sm_61`, GTX 1080 Ti) while tracking `upstream` (`CrispStrobe/CrispASR`) cleanly.

## Git Remotes & Upstream Sync
- `origin` → `https://github.com/Markon101/CrispASR-pascal-moss.git`
- `upstream` → `https://github.com/CrispStrobe/CrispASR.git` (push `DISABLED`)
- Keep `main` a fast-forward mirror of `upstream/main`; develop all fork changes on `pascal-moss-opt` (and `ggml` Pascal changes on `Markon101/ggml-pascal-moss` branch `pascal-moss-opt`).
- Upstream sync:
  `git fetch upstream && git checkout main && git merge --ff-only upstream/main && git push origin main && git checkout pascal-moss-opt && git merge main && git submodule update --init --recursive`

## Target Hardware & Required Toolchain
- **GPU:** NVIDIA GeForce GTX 1080 Ti (`sm_61`, 11 GiB GDDR5X @ 484 GB/s, 28 SMs, 3584 CUDA cores, ~45 TOPS INT8 `__dp4a`, no Tensor Cores, 1:64 FP16).
- **CPU:** Intel Core i7-6700K (4C / 8T Skylake, AVX2 + FMA + F16C).
- **CRITICAL toolchain warning:** System `/opt/cuda/bin/nvcc` is CUDA 13.5 (dropped `sm_61`) and `/usr/bin/g++` is GCC 16.2 (incompatible with CUDA 12.4). Always use the Conda `llama-turbo-61` compilers AND override Conda's default `-march=nocona`:
  ```bash
  cmake -B build -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_C_COMPILER=/home/anon/micromamba/envs/llama-turbo-61/bin/x86_64-conda-linux-gnu-cc \
    -DCMAKE_CXX_COMPILER=/home/anon/micromamba/envs/llama-turbo-61/bin/x86_64-conda-linux-gnu-c++ \
    -DCMAKE_CUDA_COMPILER=/home/anon/micromamba/envs/llama-turbo-61/bin/nvcc \
    -DCMAKE_CUDA_HOST_COMPILER=/home/anon/micromamba/envs/llama-turbo-61/bin/x86_64-conda-linux-gnu-c++ \
    -DCMAKE_C_FLAGS="-march=native -mavx2 -mfma -O3" \
    -DCMAKE_CXX_FLAGS="-march=native -mavx2 -mfma -O3" \
    -DCMAKE_EXE_LINKER_FLAGS="-Wl,--allow-shlib-undefined -Wl,-rpath,/home/anon/micromamba/envs/llama-turbo-61/lib -Wl,-rpath-link,/home/anon/micromamba/envs/llama-turbo-61/lib:/home/anon/micromamba/envs/llama-turbo-61/targets/x86_64-linux/lib:/home/anon/micromamba/envs/llama-turbo-61/targets/x86_64-linux/lib/stubs" \
    -DCMAKE_SHARED_LINKER_FLAGS="-Wl,--allow-shlib-undefined -Wl,-rpath,/home/anon/micromamba/envs/llama-turbo-61/lib -Wl,-rpath-link,/home/anon/micromamba/envs/llama-turbo-61/lib:/home/anon/micromamba/envs/llama-turbo-61/targets/x86_64-linux/lib:/home/anon/micromamba/envs/llama-turbo-61/targets/x86_64-linux/lib/stubs" \
    -DCMAKE_CUDA_ARCHITECTURES=61-real \
    -DGGML_CUDA=ON -DGGML_CUDA_FA=ON -DGGML_CUDA_GRAPHS=ON -DGGML_CUDA_NCCL=OFF \
    -DGGML_CUDA_COMPRESSION_MODE=speed -DCRISPASR_BUILD_TESTS=OFF \
    -DCMAKE_DISABLE_FIND_PACKAGE_BLAS=ON -DCMAKE_DISABLE_FIND_PACKAGE_CBLAS=ON \
    -DSENTENCEPIECE_LIB="" -DCRISPASR_AMR=OFF -DCRISPASR_OPUS=OFF -DLAME_LIBRARY="" -DOPUS_LIBRARY=""
  ninja -C build -j 8 crispasr crispasr-quantize
  ```

## Experiment & A/B Discipline
- **Never run two GPU benchmarks concurrently** (timings and `nvidia-smi` telemetry will collide).
- Benchmark every stage with `python3 experiments/bench_moss.py ...`, saving receipts under `experiments/runs/<exp_id>.json` and regenerating `experiments/RESULTS.md` (`python3 experiments/bench_moss.py --summarize`).
- Gate every optimization on **both** latency/bandwidth and transcript parity against the golden F16 baseline on `samples/jfk.wav`, `samples/multispeaker.wav`, and a 60s YouTube speech clip.
- Preserve runtime kill switches so every optimization stays A/B-testable:
  - `CRISPASR_MOSS_DIARIZE_FAST_DECODE=0` — disable cached `Lk%256` step graph & in-graph `get_rows`/`argmax`
  - `CRISPASR_MOSS_DIARIZE_LEGACY_BEAM=1` — revert to `core_beam_decode::run_with_probs` O(B·T²) replay
  - `CRISPASR_MOSS_DIARIZE_NO_FUSE_QKV=1` — disable load-time fused LLM QKV weights
  - `CRISPASR_MOSS_DIARIZE_NO_FUSE_FFN=1` — disable load-time fused LLM FFN gate+up weights (sub-byte quants such as `Q4_K`)
  - `CRISPASR_MOSS_DIARIZE_NO_GPU_TOPK=1` — disable in-graph GPU `soft_max` + `top_k` for batched beam search (`B>1`)
  - `GGML_CUDA_PASCAL_GRAPHS=1` — opt in to Pascal (`sm_61`) CUDA Graphs (default OFF: measured 1.5–4% slower on `sm_61` than direct dispatch even with `graph->uid` reuse, due to lack of Volta+ hardware graph launch and per-bucket `cudaGraphInstantiate` cost)
  - `GGML_CUDA_PASCAL_FUSE_MMVQ=0|1` — override Pascal fused MMVQ (default auto: enabled for low-register `Q8_0` where it gives +5.7% on `sm_61`, disabled for `Q4_K` where register spilling regresses -8.8%)
  - `GGML_CUDA_DISABLE_GRAPHS=1` / `GGML_CUDA_DISABLE_FUSION=1`

## Measured Pascal (`sm_61`) Findings & Defaults
- **Submodule fork:** `ggml` points to `Markon101/ggml-pascal-moss` branch `pascal-moss-opt` (`upstream` = `CrispStrobe/ggml`, push `DISABLED`).
- **Per-quant FFN strategy on GTX 1080 Ti (`sm_61`):**
  - `F16`: keep `ffn_gate`/`ffn_up` separate so `ggml-cuda` uses fused `mul_mat_vec_f + swiglu_split` (+6.9% faster, -352 MiB VRAM).
  - `Q8_0`: keep `ffn_gate`/`ffn_up` separate and enable `ggml-cuda` fused `MMVQ` for `Q8_0` (+5.7% faster, 212.5 tok/s / 18.0× RT on 60s clip, -187 MiB VRAM).
  - `Q4_K` (sub-byte quants): load-time fused `ffn_gate_up_w` + `ggml_swiglu` avoids MMVQ register spilling (247.2 tok/s / 20.9× RT at `b=1`, 162.6 tok/s / 14.3× RT at `b=4`).
- **Quantized KV (`CRISPASR_KV_QUANT=q8_0`):** Native CUDA qKV read path reduced the `Q8_0` KV penalty from 2.01× slower (`19.46 s`) down to +4% (`4.56 s` vs `4.44 s` on F16, saving ~260 MiB VRAM); keep `f16` KV as default for speed and use `q8_0` KV when VRAM-constrained.

---

# Repository Instructions (Upstream CrispASR)

- When asked to check a GitHub issue, read the whole issue before acting: the description, all comments, linked comments, and recent owner/reporter follow-ups. Treat issue comments as part of the requirements, not optional context.

## Read first, if you have it

Fresh agents should use `docs/maintenance-handoff.md` for the current completed
work, evidence and bounded next actions, then claim a task in `PLAN.md`.
`PLAN-ARCHIVE.md` and dated handoffs are historical snapshots, not active queues.

Local operational notes, when present, are in gitignored `CLAUDE.md`. Read them
for storage/worktree/job recovery; keep actual machine paths and private account
details there. Public plans and receipts use portable aliases and public run IDs.

Maintainer checkouts keep a development guide **beside** this repository, at
`../crispasr-crispembed-dev.md` — a sibling of the repo root, not a file inside
it, and deliberately not tracked here (it spans CrispASR *and* CrispEmbed).

**If that file exists, read it in full before writing any code.** It is the
method, and it is not summarised anywhere: the hard rules, the
convert → quantize → dump-reference → diff → parity port pipeline, the ggml and
GPU-portability gotchas, the A/B discipline, and the storage layout. Where it
and this file disagree, it wins.

If it is not there you are on an ordinary clone — nothing is missing from the
build or the tests. Use the map below, `README.md` and `docs/`.

## Where things live

Read this before opening any of them: together they are >2 MB, and only the
development guide above is meant to be read end to end.

| Need | Read |
|---|---|
| A specific past lesson ("has this bitten us?") | `docs/LEARNINGS-INDEX.md` first — 272 lessons by topic and by model — then grep the heading in `LEARNINGS.md` |
| Is this backend fast / which quant ships | `PERFORMANCE.md` |
| What is in flight right now | `PLAN.md` — and claim your task there before starting |
| What already shipped | `HISTORY.md` — archive; consult to confirm a claim, never as a plan |
| Adding a backend | `docs/contributing.md` (12-point checklist) |
| Build, test, lint commands | `README.md`, and the development guide above |

Two habits that repeatedly cost time here:

- **`PLAN.md` and `HISTORY.md` prose goes stale.** Items marked OPEN are often
  already shipped. Audit against the CODE, never the note.
- **Auto-detection working in the CLI proves nothing about the bindings.** The
  CLI has a filename pass that short-circuits the GGUF-architecture table the C
  ABI depends on; test through the C ABI. (Issue #335.)

## Regenerated files — do not hand-edit

- `docs/LEARNINGS-INDEX.md` → `python tools/gen-learnings-index.py` (CI gates it
  with `--check`; adding a `##` section to `LEARNINGS.md` shifts every line
  number it cites).
- Feature matrix (`docs/feature-matrix.md`, `docs/feature-matrix.html`) and documentation backend counts (`README.md`, `docs/getting-started.md`, etc.) → `python tools/gen-feature-matrix.py` (CI gates it with `--check`).
- `bindings/go/whisper.go` cgo `LDFLAGS` → `python tools/sync_go_cgo_ldflags.py`.

- Ruby Session/Stream/Chat context guard declarations and registrations →
  `python tools/sync_ruby_context_guards.py` (`--check` runs in the Ruby ABI probe).
