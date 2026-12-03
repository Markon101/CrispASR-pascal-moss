#!/usr/bin/env python3
"""Benchmark & telemetry harness for Pascal-MOSS CrispASR experiments."""

import argparse
import difflib
import glob
import json
import os
import re
import statistics
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

GTX1080TI_PEAK_BW_GBS = 484.0


def read_proc_stat():
    """Return dict of cpu_name -> (busy_ticks, total_ticks) from /proc/stat."""
    out = {}
    try:
        with open("/proc/stat", "r", encoding="utf-8") as f:
            for line in f:
                if not line.startswith("cpu"):
                    break
                parts = line.split()
                name = parts[0]
                vals = [int(x) for x in parts[1:]]
                idle = vals[3] + (vals[4] if len(vals) > 4 else 0)
                total = sum(vals)
                out[name] = (total - idle, total)
    except OSError:
        pass
    return out


def read_pid_stat(pid: int):
    """Return (utime_plus_stime_ticks, threads, rss_kb) for pid."""
    cpu_ticks = None
    threads = None
    rss_kb = None
    try:
        with open(f"/proc/{pid}/stat", "r", encoding="utf-8") as f:
            data = f.read()
        rparen = data.rfind(")")
        if rparen != -1:
            fields = data[rparen + 2 :].split()
            # fields[11]=utime, [12]=stime, [17]=num_threads
            cpu_ticks = int(fields[11]) + int(fields[12])
            threads = int(fields[17])
    except (OSError, ValueError, IndexError):
        pass
    try:
        with open(f"/proc/{pid}/status", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmRSS:") or line.startswith("VmHWM:"):
                    parts = line.split()
                    if line.startswith("VmHWM:") and len(parts) >= 2:
                        rss_kb = max(rss_kb or 0, int(parts[1]))
                    elif line.startswith("VmRSS:") and len(parts) >= 2 and rss_kb is None:
                        rss_kb = int(parts[1])
    except (OSError, ValueError):
        pass
    return cpu_ticks, threads, rss_kb


def query_nvidia_smi():
    """Return single-GPU metrics dict from nvidia-smi."""
    cmd = [
        "nvidia-smi",
        "--query-gpu=utilization.gpu,utilization.memory,memory.used,power.draw,temperature.gpu,clocks.current.sm,clocks.current.memory",
        "--format=csv,noheader,nounits",
    ]
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=1.0, check=False)
        if res.returncode != 0 or not res.stdout.strip():
            return None
        line = res.stdout.strip().splitlines()[0]
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 7:
            return None
        return {
            "gpu_util": float(parts[0]),
            "mem_util": float(parts[1]),
            "vram_mib": float(parts[2]),
            "power_w": float(parts[3]),
            "temp_c": float(parts[4]),
            "sm_mhz": float(parts[5]),
            "mem_mhz": float(parts[6]),
        }
    except Exception:
        return None


def stats_summary(vals):
    if not vals:
        return None
    s = sorted(vals)
    p95_idx = min(len(s) - 1, int(0.95 * (len(s) - 1)))
    return {
        "mean": round(statistics.mean(vals), 2),
        "p50": round(statistics.median(vals), 2),
        "p95": round(s[p95_idx], 2),
        "max": round(max(vals), 2),
        "min": round(min(vals), 2),
        "n": len(vals),
    }


def infer_llm_bytes_per_tok(model_path: str) -> tuple[float, str]:
    name = os.path.basename(model_path).lower()
    if "q4k_pascal" in name or "q4_k_pascal" in name:
        # 28L Qwen3-0.6B (~438M weights @ Q4_K ~0.58 B/param -> ~255 MB) + tied q8_0 embed (155.6M * ~1.0625 B -> ~165 MB)
        return 0.413e9, "q4k_pascal"
    if "q4_k" in name or "q4k" in name:
        # Q4_K LLM (~255 MB) + F16 embed (~311 MB)
        return 0.566e9, "q4_k"
    if "q8_pascal" in name:
        # Q8_0 LLM (~465 MB) + Q8_0 embed (~165 MB)
        return 0.630e9, "q8_pascal"
    if "q8_0" in name or "q8" in name:
        # Q8_0 LLM (~465 MB) + F16 embed (~311 MB)
        return 0.776e9, "q8_0"
    # F16 default (~438M * 2 + 155.6M * 2)
    return 1.187e9, "f16"


def normalize_words(text: str) -> list[str]:
    # Strip speaker tags like (Speaker 1) and punctuation for word-level comparison
    cleaned = re.sub(r"\(Speaker\s+\d+\)", " ", text)
    cleaned = re.sub(r"[^\w\s']", " ", cleaned.lower())
    return cleaned.split()


def compute_parity(cand_text: str, ref_text: str) -> dict:
    cand_norm = cand_text.strip()
    ref_norm = ref_text.strip()
    exact = cand_norm == ref_norm
    cw = normalize_words(cand_norm)
    rw = normalize_words(ref_norm)
    sm = difflib.SequenceMatcher(a=rw, b=cw)
    word_ratio = round(sm.ratio() * 100.0, 2)
    cand_spk = len(re.findall(r"\(Speaker\s+\d+\)", cand_norm))
    ref_spk = len(re.findall(r"\(Speaker\s+\d+\)", ref_norm))
    return {
        "exact_match": exact,
        "word_similarity_pct": word_ratio,
        "cand_words": len(cw),
        "ref_words": len(rw),
        "cand_speaker_turns": cand_spk,
        "ref_speaker_turns": ref_spk,
    }


def parse_stderr(stderr_text: str) -> dict:
    mel_stft_ms = 0.0
    mel_proj_ms = 0.0
    mel_stft_threads = []
    mel_proj_threads = []
    for m in re.finditer(r"core_mel:\s+STFT\s+\d+\s+frames.*?([\d.]+)\s+ms\s+\[(\d+)\s+thread", stderr_text):
        mel_stft_ms += float(m.group(1))
        mel_stft_threads.append(int(m.group(2)))
    for m in re.finditer(r"core_mel:\s+projection\s+\d+\s+frames\s+([\d.]+)\s+ms\s+\[(\d+)\s+thread", stderr_text):
        mel_proj_ms += float(m.group(1))
        mel_proj_threads.append(int(m.group(2)))

    stages = {}
    for m in re.finditer(r"moss_diarize_bench:\s+([a-zA-Z0-9_]+)\s+([\d.]+)\s+ms", stderr_text):
        k = m.group(1)
        stages.setdefault(k, []).append(float(m.group(2)))

    prompts = [int(x) for x in re.findall(r"moss_diarize:\s+\d+\s+enc,\s+\d+\s+merged,\s+(\d+)\s+prompt tokens", stderr_text)]
    gen_tokens = [int(x) for x in re.findall(r"moss_diarize:\s+(\d+)\s+tokens:", stderr_text)]

    audio_s = None
    backend_total_s = None
    realtime_x = None
    m_tr = re.search(r"crispasr:\s+transcribed\s+([\d.]+)s\s+audio\s+in\s+([\d.]+)s\s+\(([\d.]+)x\s+realtime\)", stderr_text)
    if m_tr:
        audio_s = float(m_tr.group(1))
        backend_total_s = float(m_tr.group(2))
        realtime_x = float(m_tr.group(3))

    cuda_graph_disabled = "disabling CUDA graphs due to GPU architecture" in stderr_text
    cuda_graph_pascal_enabled = "ggml_cuda: Pascal (sm_61) CUDA graphs enabled" in stderr_text
    cuda_graph_captured = re.findall(r"ggml_cuda_graph.*|CUDA graph warmup complete|Pascal \(sm_61\) CUDA graphs enabled", stderr_text)
    step_cache_hits = re.findall(r"moss_diarize:\s+step-graph cache.*", stderr_text)

    return {
        "mel_stft_ms": round(mel_stft_ms, 2),
        "mel_proj_ms": round(mel_proj_ms, 2),
        "mel_total_ms": round(mel_stft_ms + mel_proj_ms, 2),
        "mel_stft_threads": mel_stft_threads,
        "mel_proj_threads": mel_proj_threads,
        "stages_ms": {k: round(sum(v), 2) for k, v in stages.items()},
        "stages_per_chunk_ms": {k: [round(x, 2) for x in v] for k, v in stages.items()},
        "prompt_tokens": prompts,
        "generated_tokens": gen_tokens,
        "total_generated_tokens": sum(gen_tokens),
        "audio_s": audio_s,
        "backend_total_s": backend_total_s,
        "backend_realtime_x": realtime_x,
        "cuda_graph_disabled_arch": cuda_graph_disabled,
        "cuda_graph_pascal_enabled": cuda_graph_pascal_enabled,
        "cuda_graph_notes": cuda_graph_captured[:10],
        "step_cache_notes": step_cache_hits[:10],
    }


def run_benchmark(args) -> dict:
    repo_root = Path(__file__).resolve().parent.parent
    bin_path = str((repo_root / args.bin).resolve()) if not os.path.isabs(args.bin) else args.bin
    audio_path = str((repo_root / args.audio).resolve()) if not os.path.isabs(args.audio) else args.audio
    model_path = str((repo_root / args.model).resolve()) if not os.path.isabs(args.model) else args.model

    env = os.environ.copy()
    env["CRISPASR_MOSS_DIARIZE_BENCH"] = "1"
    env["CRISPASR_MEL_TIMING"] = "1"
    for kv in args.env:
        if "=" not in kv:
            raise ValueError(f"--env must be KEY=VAL, got {kv}")
        k, v = kv.split("=", 1)
        env[k] = v

    cmd = [
        bin_path,
        "--gpu-backend",
        "cuda",
        "-m",
        model_path,
        "-l",
        args.language,
        "--chunk-seconds",
        str(args.chunk_seconds),
        "--chunk-overlap",
        str(args.chunk_overlap),
        "--max-new-tokens",
        str(args.max_new_tokens),
        "--beam-size",
        str(args.beam_size),
        "--lcs-dedup",
        "on",
        "-nt",
        "-f",
        audio_path,
    ]

    idle_gpu = query_nvidia_smi()
    baseline_vram_mib = idle_gpu["vram_mib"] if idle_gpu else 0.0

    gpu_samples = []
    proc_cpu_pct_samples = []
    per_core_samples = {f"cpu{i}": [] for i in range(os.cpu_count() or 8)}
    sys_cpu_samples = []
    peak_rss_kb = 0
    peak_threads = 0

    clk_tck = os.sysconf(os.sysconf_names["SC_CLK_TCK"])
    stop_evt = threading.Event()

    t0 = time.perf_counter()
    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
    )

    def sampler():
        nonlocal peak_rss_kb, peak_threads
        prev_sys = read_proc_stat()
        prev_pid_ticks, _, _ = read_pid_stat(proc.pid)
        prev_t = time.perf_counter()
        while not stop_evt.is_set():
            time.sleep(0.05)
            now_t = time.perf_counter()
            dt = max(now_t - prev_t, 1e-4)
            prev_t = now_t

            g = query_nvidia_smi()
            if g:
                gpu_samples.append(g)

            cur_sys = read_proc_stat()
            if prev_sys and cur_sys:
                for k, (b1, tot1) in cur_sys.items():
                    if k in prev_sys:
                        b0, tot0 = prev_sys[k]
                        dtot = tot1 - tot0
                        if dtot > 0:
                            pct = 100.0 * (b1 - b0) / dtot
                            if k == "cpu":
                                sys_cpu_samples.append(pct)
                            elif k in per_core_samples:
                                per_core_samples[k].append(pct)
            prev_sys = cur_sys

            ticks, th, rss = read_pid_stat(proc.pid)
            if ticks is not None and prev_pid_ticks is not None:
                proc_cpu_pct_samples.append(100.0 * ((ticks - prev_pid_ticks) / clk_tck) / dt)
            if ticks is not None:
                prev_pid_ticks = ticks
            if th is not None:
                peak_threads = max(peak_threads, th)
            if rss is not None:
                peak_rss_kb = max(peak_rss_kb, rss)

    th = threading.Thread(target=sampler, daemon=True)
    th.start()
    stdout_text, stderr_text = proc.communicate()
    t1 = time.perf_counter()
    stop_evt.set()
    th.join(timeout=2.0)

    wall_s = round(t1 - t0, 4)
    if proc.returncode != 0:
        sys.stderr.write(stderr_text)
        raise RuntimeError(f"Benchmark command failed with exit code {proc.returncode}")

    parsed = parse_stderr(stderr_text)
    stages = parsed["stages_ms"]
    total_tok = parsed["total_generated_tokens"]
    enc_ms = stages.get("encoder", 0.0)
    adapt_ms = stages.get("adaptor", 0.0)
    prefill_ms = stages.get("prefill", None)
    decode_ms = stages.get("decode", None)
    # If explicit prefill/decode timers aren't emitted yet (baseline binary), infer decode+prefill = total - encoder - adaptor
    backend_sum_total_ms = stages.get("total", (parsed["backend_total_s"] or wall_s) * 1000.0)
    decode_or_lm_ms = decode_ms if decode_ms is not None else max(0.0, backend_sum_total_ms - enc_ms - adapt_ms)

    # Compute per-step decode timing & bandwidth estimate
    llm_bytes, quant_tag = infer_llm_bytes_per_tok(model_path)
    if args.llm_bytes_per_tok:
        llm_bytes = args.llm_bytes_per_tok
    kv_quant = env.get("CRISPASR_KV_QUANT", "f16").lower()
    if kv_quant == "q8_0":
        kv_bytes_per_tok = 60928.0
    elif kv_quant == "q4_0":
        kv_bytes_per_tok = 32256.0
    else:
        kv_bytes_per_tok = 114688.0
    avg_prompt = statistics.mean(parsed["prompt_tokens"]) if parsed["prompt_tokens"] else 200.0
    avg_gen = statistics.mean(parsed["generated_tokens"]) if parsed["generated_tokens"] else 100.0
    avg_ctx = avg_prompt + 0.5 * avg_gen
    avg_kv_bytes = avg_ctx * kv_bytes_per_tok

    n_chunks = max(1, len(parsed["generated_tokens"]))
    # Estimate steps: for decode_ms (excludes prefill), steps ~= total_tok (or total_tok - n_chunks? prefill predicts step 0!)
    # Step 0 comes from prefill; remaining (tok - 1) steps per chunk run decode loop, or if eos wasn't hit, same.
    decode_steps = max(1, total_tok - n_chunks) if decode_ms is not None else max(1, total_tok)
    decode_ms_per_tok = round(decode_or_lm_ms / decode_steps, 3) if total_tok > 0 else None
    decode_tok_per_s = round(1000.0 / decode_ms_per_tok, 2) if decode_ms_per_tok and decode_ms_per_tok > 0 else None

    # Bandwidth estimation:
    # - Greedy (B=1): reads llm_bytes + avg_kv_bytes per step.
    # - Batched beam (B>1, fast beam): reads llm_bytes ONCE + B * avg_kv_bytes per step.
    # - Legacy beam (B>1, O(B*T^2)): reads ~B * (T/2) * llm_bytes per token; we still report effective weight+KV bytes for 1 pass * B as lower bound or mark legacy.
    is_legacy_beam = args.beam_size > 1 and env.get("CRISPASR_MOSS_DIARIZE_LEGACY_BEAM", "0") == "1"
    est_bw_gbs = None
    est_bw_pct = None
    if decode_ms_per_tok and decode_ms_per_tok > 0:
        if args.beam_size == 1:
            bytes_per_step = llm_bytes + avg_kv_bytes
            est_bw_gbs = round((bytes_per_step / 1e9) / (decode_ms_per_tok / 1000.0), 1)
        elif not is_legacy_beam and not args.legacy_beam_baseline:
            bytes_per_step = llm_bytes + args.beam_size * avg_kv_bytes
            est_bw_gbs = round((bytes_per_step / 1e9) / (decode_ms_per_tok / 1000.0), 1)
        if est_bw_gbs is not None:
            est_bw_pct = round(100.0 * est_bw_gbs / GTX1080TI_PEAK_BW_GBS, 1)

    wall_rt = round(parsed["audio_s"] / wall_s, 2) if parsed["audio_s"] and wall_s > 0 else None

    transcript_text = stdout_text.strip()
    if args.save_ref:
        ref_out = (repo_root / args.save_ref) if not os.path.isabs(args.save_ref) else Path(args.save_ref)
        ref_out.parent.mkdir(parents=True, exist_ok=True)
        ref_out.write_text(transcript_text + "\n", encoding="utf-8")

    parity = None
    if args.ref_text:
        ref_p = (repo_root / args.ref_text) if not os.path.isabs(args.ref_text) else Path(args.ref_text)
        if ref_p.exists():
            parity = compute_parity(transcript_text, ref_p.read_text(encoding="utf-8"))

    vram_peaks = [g["vram_mib"] for g in gpu_samples]
    peak_vram_total = round(max(vram_peaks), 1) if vram_peaks else None
    peak_vram_delta = round(peak_vram_total - baseline_vram_mib, 1) if peak_vram_total is not None else None

    per_core_summary = {}
    for k, v in sorted(per_core_samples.items()):
        if v:
            per_core_summary[k] = {"mean": round(statistics.mean(v), 1), "max": round(max(v), 1)}

    record = {
        "exp_id": args.exp_id,
        "label": args.label,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "audio": args.audio,
        "model": os.path.basename(model_path),
        "quant_tag": quant_tag,
        "beam_size": args.beam_size,
        "chunk_seconds": args.chunk_seconds,
        "chunk_overlap": args.chunk_overlap,
        "env_overrides": args.env,
        "timing": {
            "wall_s": wall_s,
            "wall_realtime_x": wall_rt,
            "backend_total_s": parsed["backend_total_s"],
            "backend_realtime_x": parsed["backend_realtime_x"],
            "stages_ms": stages,
            "mel_stft_ms": parsed["mel_stft_ms"],
            "mel_proj_ms": parsed["mel_proj_ms"],
            "mel_total_ms": parsed["mel_total_ms"],
            "total_generated_tokens": total_tok,
            "decode_steps_est": decode_steps,
            "decode_ms_per_tok": decode_ms_per_tok,
            "decode_tok_per_s": decode_tok_per_s,
            "est_decode_bw_gbs": est_bw_gbs,
            "est_decode_bw_pct_peak": est_bw_pct,
        },
        "gpu_telemetry": {
            "baseline_vram_mib": baseline_vram_mib,
            "peak_vram_total_mib": peak_vram_total,
            "peak_vram_delta_mib": peak_vram_delta,
            "gpu_util_pct": stats_summary([g["gpu_util"] for g in gpu_samples]),
            "mem_ctrl_util_pct": stats_summary([g["mem_util"] for g in gpu_samples]),
            "power_w": stats_summary([g["power_w"] for g in gpu_samples]),
            "temp_c": stats_summary([g["temp_c"] for g in gpu_samples]),
            "sm_mhz": stats_summary([g["sm_mhz"] for g in gpu_samples]),
            "mem_mhz": stats_summary([g["mem_mhz"] for g in gpu_samples]),
        },
        "cpu_telemetry": {
            "proc_cpu_pct": stats_summary(proc_cpu_pct_samples),
            "sys_cpu_pct": stats_summary(sys_cpu_samples),
            "per_core_pct": per_core_summary,
            "peak_rss_mib": round(peak_rss_kb / 1024.0, 1) if peak_rss_kb else None,
            "peak_threads": peak_threads,
            "mel_stft_threads": parsed["mel_stft_threads"],
            "mel_proj_threads": parsed["mel_proj_threads"],
        },
        "ggml_notes": {
            "cuda_graph_disabled_arch": parsed["cuda_graph_disabled_arch"],
            "cuda_graph_pascal_enabled": parsed["cuda_graph_pascal_enabled"],
            "cuda_graph_notes": parsed["cuda_graph_notes"],
            "step_cache_notes": parsed["step_cache_notes"],
        },
        "parity": parity,
        "transcript": transcript_text,
    }

    out_dir = (repo_root / args.out_dir) if not os.path.isabs(args.out_dir) else Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / f"{args.exp_id}.json"
    out_file.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(
        f"[{args.exp_id}] wall={wall_s:.2f}s backend={parsed['backend_total_s']}s "
        f"({parsed['backend_realtime_x']}x RT) enc={enc_ms:.1f}ms mel={parsed['mel_total_ms']:.1f}ms "
        f"dec={decode_ms_per_tok}ms/tok ({decode_tok_per_s} tok/s) bw~={est_bw_gbs}GB/s ({est_bw_pct}%) "
        f"GPU={record['gpu_telemetry']['gpu_util_pct']['mean'] if record['gpu_telemetry']['gpu_util_pct'] else '?'}% "
        f"VRAM+={peak_vram_delta}MiB CPU={record['cpu_telemetry']['proc_cpu_pct']['mean'] if record['cpu_telemetry']['proc_cpu_pct'] else '?'}% "
        f"parity={parity['word_similarity_pct'] if parity else 'N/A'}%"
    )
    return record


def summarize(repo_root: Path, runs_dir: Path, out_md: Path):
    files = sorted(glob.glob(str(runs_dir / "*.json")))
    records = [json.loads(Path(f).read_text(encoding="utf-8")) for f in files]
    lines = [
        "# Pascal-MOSS Experiment Results",
        "",
        f"Generated: `{datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')}`  ",
        "Hardware: `NVIDIA GeForce GTX 1080 Ti (sm_61, 484 GB/s GDDR5X)` + `Intel i7-6700K (4C/8T AVX2)`",
        "",
        "## Timing & Throughput Summary",
        "",
        "| Exp ID | Label | Audio | Quant | Beam | Wall (s) | Backend (s) | RT (×) | Enc (ms) | Mel (ms) | Prefill (ms) | Dec (ms/tok) | Tok/s | Est BW (GB/s) | Parity |",
        "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in records:
        t = r["timing"]
        st = t.get("stages_ms", {})
        par = r.get("parity")
        par_s = ("EXACT" if par["exact_match"] else f"{par['word_similarity_pct']}%") if par else "-"
        pre_s = f"{st['prefill']:.1f}" if "prefill" in st else "-"
        bw_s = f"{t['est_decode_bw_gbs']} ({t['est_decode_bw_pct_peak']}%)" if t.get("est_decode_bw_gbs") else "-"
        audio_name = os.path.basename(r["audio"])
        if len(audio_name) > 22:
            audio_name = audio_name[:19] + "..."
        lines.append(
            f"| `{r['exp_id']}` | {r['label']} | `{audio_name}` | `{r['quant_tag']}` | {r['beam_size']} | "
            f"{t['wall_s']:.2f} | {t['backend_total_s'] or 0:.2f} | {t['backend_realtime_x'] or 0:.2f}× | "
            f"{st.get('encoder', 0):.1f} | {t.get('mel_total_ms', 0):.1f} | {pre_s} | "
            f"{t.get('decode_ms_per_tok') or '-'} | {t.get('decode_tok_per_s') or '-'} | {bw_s} | {par_s} |"
        )

    lines += [
        "",
        "## Processor, VRAM & Memory Telemetry",
        "",
        "| Exp ID | GPU Util (mean/max %) | Mem Ctrl (mean/max %) | VRAM Delta / Total (MiB) | Power (mean/max W) | SM / Mem MHz | Proc CPU (mean/max %) | Peak RSS (MiB) | CUDA Graphs Active? |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in records:
        g = r["gpu_telemetry"]
        c = r["cpu_telemetry"]
        gu = g.get("gpu_util_pct") or {}
        mu = g.get("mem_ctrl_util_pct") or {}
        pw = g.get("power_w") or {}
        sm = g.get("sm_mhz") or {}
        mm = g.get("mem_mhz") or {}
        pc = c.get("proc_cpu_pct") or {}
        notes = r.get("ggml_notes", {})
        env_ov = r.get("env_overrides", [])
        if "GGML_CUDA_DISABLE_GRAPHS=1" in env_ov:
            cg_s = "No (disabled)"
        elif notes.get("cuda_graph_pascal_enabled"):
            cg_s = "Yes (`sm_61`)"
        else:
            cg_s = "No (`cc<700`)"
        lines.append(
            f"| `{r['exp_id']}` | {gu.get('mean', '-')}/{gu.get('max', '-')} | {mu.get('mean', '-')}/{mu.get('max', '-')} | "
            f"+{g.get('peak_vram_delta_mib', '-')} / {g.get('peak_vram_total_mib', '-')} | "
            f"{pw.get('mean', '-')}/{pw.get('max', '-')} | {sm.get('mean', '-')}/{mm.get('mean', '-')} | "
            f"{pc.get('mean', '-')}/{pc.get('max', '-')} | {c.get('peak_rss_mib', '-')} | {cg_s} |"
        )

    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Updated {out_md} ({len(records)} runs)")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--exp-id")
    p.add_argument("--label", default="")
    p.add_argument("--bin", default="build/bin/crispasr")
    p.add_argument("--model", default="/home/anon/git/CrispASR/models/moss/moss-transcribe-diarize-0.9b-f16.gguf")
    p.add_argument("--audio", default="samples/jfk.wav")
    p.add_argument("--language", default="en")
    p.add_argument("--beam-size", type=int, default=1)
    p.add_argument("--chunk-seconds", type=int, default=52)
    p.add_argument("--chunk-overlap", type=int, default=4)
    p.add_argument("--max-new-tokens", type=int, default=4096)
    p.add_argument("--env", action="append", default=[])
    p.add_argument("--ref-text", default=None)
    p.add_argument("--save-ref", default=None)
    p.add_argument("--llm-bytes-per-tok", type=float, default=None)
    p.add_argument("--legacy-beam-baseline", action="store_true")
    p.add_argument("--out-dir", default="experiments/runs")
    p.add_argument("--summarize", action="store_true")
    args = p.parse_args()

    repo_root = Path(__file__).resolve().parent.parent
    runs_dir = (repo_root / args.out_dir) if not os.path.isabs(args.out_dir) else Path(args.out_dir)

    if args.exp_id:
        run_benchmark(args)
    if args.summarize or not args.exp_id:
        summarize(repo_root, runs_dir, repo_root / "experiments" / "RESULTS.md")


if __name__ == "__main__":
    main()
