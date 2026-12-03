# MOSS Pascal (`sm_61`) Experiments & Telemetry

This directory tracks reproducible benchmarks, processor/memory telemetry, and transcript parity across optimization stages on the GTX 1080 Ti (`sm_61`) + i7-6700K host.

## Fixtures
- `samples/jfk.wav` (11.0 s, single speaker, ~70 generated tokens)
- `samples/multispeaker.wav` (31.5 s, multi-speaker diarization)
- `/tmp/pascal_bench_clip60.wav` (60.0 s slice of YouTube speech, `--chunk-seconds 52 --chunk-overlap 4`)

## Usage

Run one experiment (never run two GPU benchmarks simultaneously):
```bash
python3 experiments/bench_moss.py \
  --exp-id exp00_base_jfk_f16_b1 \
  --label "Baseline F16 beam=1" \
  --model /home/anon/git/CrispASR/models/moss/moss-transcribe-diarize-0.9b-f16.gguf \
  --audio samples/jfk.wav \
  --beam-size 1 \
  --save-ref experiments/refs/jfk_f16_b1.txt
```

Compare against a golden reference and auto-update `experiments/RESULTS.md`:
```bash
python3 experiments/bench_moss.py \
  --exp-id exp01_jfk_f16_b4 \
  --label "Stage 1a F16 batched beam=4" \
  --model /home/anon/git/CrispASR/models/moss/moss-transcribe-diarize-0.9b-f16.gguf \
  --audio samples/jfk.wav \
  --beam-size 4 \
  --ref-text experiments/refs/jfk_f16_b4.txt \
  --summarize
```

Regenerate `experiments/RESULTS.md` only:
```bash
python3 experiments/bench_moss.py --summarize
```

## Telemetry & Bandwidth Estimation Notes
- **GPU sampling (50 ms):** `nvidia-smi` queries `utilization.gpu`, `utilization.memory`, `memory.used`, `power.draw`, `temperature.gpu`, `clocks.current.sm`, `clocks.current.memory`.
- **CPU sampling (50 ms):** Reads `/proc/<pid>/stat` (process CPU % across all cores, e.g., `400%` = 4 full logical CPUs), `/proc/stat` per-core `cpu0..cpu7` delta utilization %, and `/proc/<pid>/status` (`VmHWM` peak RSS, `Threads`).
- **Estimated decode memory bandwidth (`est_decode_bw_gbs`):**
  - Approximates bytes moved from VRAM per decode step (`llm_weights_bytes + batch * avg_kv_bytes`) divided by measured per-step decode time (`decode_ms / n_steps`), expressed in GB/s and `% of 484 GB/s` (GTX 1080 Ti GDDR5X theoretical peak).
  - Model weight read footprints per decode step (28 Qwen3-0.6B layers + tied `1024 x 151936` `lm_head`):
    - `F16`: `~1.20 GB` (`438M + 155.6M` params × 2 B)
    - `q8_pascal` (`q8_0` LLM + `q8_0` tied `lm_head`): `~0.633 GB`
    - `q4k_pascal` (`q4_k` LLM + `q8_0` tied `lm_head`): `~0.413 GB`
  - KV cache read per step (28 layers × 8 KV heads × 128 hd × 2 (K+V)):
    - `F16` KV = `114,688 B/token`, `Q8_0` KV = `60,928 B/token` (`34 B/32 elems`).
