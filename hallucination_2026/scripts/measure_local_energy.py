#!/usr/bin/env python3
"""
Standalone calibrated hardware energy-per-token probe for local models, served by Ollama or by any
OpenAI-compatible server (mlx_lm.server, llama.cpp, LM Studio).

Measures:
  1. Baseline idle GPU power draw (watts) with VRAM unloaded.
  2. Active decode power draw (watts), decode tokens/sec, total Joules/token,
     marginal (above-idle) Joules/token, and Wh per 1,000 tokens over standardized prompts.

This lets us compute true hardware energy (Wh per right answer) both for local runs
and for open-weight models whose quality scores were measured via cloud API.

Usage:
  python3 hallucination_2026/scripts/measure_local_energy.py \
    --endpoint http://<ollama-host>:11434 \
    --power-cmd 'ssh -o BatchMode=yes -o ConnectTimeout=4 <gpu-host> "nvidia-smi --query-gpu=power.draw --format=csv,noheader,nounits"' \
    --gpu-name "NVIDIA GeForce RTX 4070 Ti" \
    --models "bonsai-2:27b,gemma4:e4b-it-q4_K_M,granite4.2:8b,hf.co/owao/Nanbeige4.2-3B-GGUF:Q4_K_M"

A build served over the OpenAI wire (Apple silicon through mlx_lm.server). The meter is a powermetrics
log that someone with root starts; read_powermetrics_watts.py reads the whole chip from it and reads
nothing once the log stops growing:
  sudo powermetrics -i 500 --samplers cpu_power,gpu_power -o /tmp/powermetrics.log
  python3 hallucination_2026/scripts/measure_local_energy.py \
    --wire openai-chat --endpoint http://127.0.0.1:<port>/v1 \
    --power-cmd "python3 hallucination_2026/scripts/read_powermetrics_watts.py /tmp/powermetrics.log" \
    --gpu-name "Apple M4 Max" --meter "whole chip (CPU + GPU + ANE), powermetrics" \
    --models "mlx-community/<build>" --out hallucination_2026/results/local/energy_calibration_<machine>.json

The calibration file names the hardware, never the endpoint: this repository is public.
"""
from __future__ import annotations

import argparse
import json
import statistics
import time
import urllib.request
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from power_monitor import GpuPowerMonitor, query_power_cmd


CALIBRATION_PROMPTS = [
    "Explain in clear, structured prose how a B-tree database index handles page splits during sequential versus random key insertions. Write around 220 words.",
    "Summarize the core trade-offs between optimistic concurrency control and two-phase locking in distributed relational databases. Write around 220 words.",
    "Describe how TLS 1.3 reduces handshake latency compared to TLS 1.2 while strengthening forward secrecy guarantees. Write around 220 words.",
]


def _ollama_unload(endpoint: str, model: str) -> None:
    req = urllib.request.Request(
        f"{endpoint.rstrip('/')}/api/generate",
        data=json.dumps({"model": model, "keep_alive": 0}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=15):
            pass
    except Exception:
        pass


def _ollama_tags_sizes(endpoint: str) -> Dict[str, int]:
    try:
        with urllib.request.urlopen(f"{endpoint.rstrip('/')}/api/tags", timeout=10) as r:
            data = json.loads(r.read().decode("utf-8"))
        return {m["name"]: int(m.get("size") or 0) for m in data.get("models", [])}
    except Exception:
        return {}


def _ollama_chat_once(endpoint: str, model: str, prompt: str, num_predict: int = 320, num_ctx: int = 8192) -> Dict[str, Any]:
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
        "options": {"temperature": 0.0, "num_predict": num_predict, "num_ctx": num_ctx},
    }
    req = urllib.request.Request(
        f"{endpoint.rstrip('/')}/api/chat",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=240) as r:
        return json.loads(r.read().decode("utf-8"))


def _openai_chat_once(endpoint: str, model: str, prompt: str, max_tokens: int = 320) -> Dict[str, Any]:
    """One chat call on an OpenAI-compatible server, answered in the two fields the probe reads from Ollama."""
    payload = {"model": model, "messages": [{"role": "user", "content": prompt}], "stream": False, "temperature": 0.0, "max_tokens": max_tokens}
    req = urllib.request.Request(
        f"{endpoint.rstrip('/')}/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=600) as r:
        data = json.loads(r.read().decode("utf-8"))
    # No count reported is no count: the run is then dropped, never divided by a guess.
    return {"eval_count": int((data.get("usage") or {}).get("completion_tokens") or 0), "eval_duration": 0}


def measure_idle_watts(power_cmd: str, samples: int = 5, interval: float = 1.0) -> Optional[float]:
    readings: List[float] = []
    for _ in range(samples):
        w = query_power_cmd(power_cmd)
        if w is not None:
            readings.append(w)
        time.sleep(interval)
    return round(statistics.median(readings), 2) if readings else None


def probe_model_energy(
    endpoint: str,
    model: str,
    power_cmd: str,
    *,
    idle_watts: Optional[float],
    size_bytes: Optional[int] = None,
    num_predict: int = 320,
    num_ctx: int = 8192,
    wire: str = "ollama-chat",
    reader: Optional[Callable[[], Optional[float]]] = None,
) -> Dict[str, Any]:
    if wire == "ollama-chat":
        def chat(prompt: str, tokens: int) -> Dict[str, Any]:
            return _ollama_chat_once(endpoint, model, prompt, num_predict=tokens, num_ctx=num_ctx)
    elif wire == "openai-chat":
        def chat(prompt: str, tokens: int) -> Dict[str, Any]:
            return _openai_chat_once(endpoint, model, prompt, max_tokens=tokens)
    else:
        raise ValueError(f"unknown wire: {wire}")

    # Warm-up load so model loading disk/PCIe spike isn't mixed into decode energy.
    chat("Say ok.", 16)

    monitor = GpuPowerMonitor(power_cmd, poll_seconds=0.6, idle_watts=idle_watts, reader=reader).start()
    runs: List[Dict[str, Any]] = []
    try:
        for prompt in CALIBRATION_PROMPTS:
            t0 = time.time()
            resp = chat(prompt, num_predict)
            t1 = time.time()
            eval_count = int(resp.get("eval_count") or 0)
            eval_ns = int(resp.get("eval_duration") or 0)
            # Ollama times the decode itself. The OpenAI wire does not, so its rate is over the whole call, prompt included.
            decode_tps = (
                round(eval_count / (eval_ns / 1e9), 2) if eval_count > 0 and eval_ns > 0
                else round(eval_count / (t1 - t0), 2) if eval_count > 0 and wire == "openai-chat" and t1 > t0
                else None
            )
            energy = monitor.snapshot_interval(t0, t1, eval_count)
            runs.append({
                "completion_tokens": eval_count,
                "decode_tokens_per_second": decode_tps,
                "wall_seconds": round(t1 - t0, 3),
                **energy,
            })
    finally:
        monitor.stop()
        if wire == "ollama-chat":
            _ollama_unload(endpoint, model)

    valid = [r for r in runs if r.get("completion_tokens", 0) > 0 and r.get("joules_per_token")]
    if not valid:
        return {"model": model, "error": "no valid energy samples", "runs": runs}

    tot_tok = sum(r["completion_tokens"] for r in valid)
    tot_j = sum(r["energy_joules"] for r in valid)
    tot_mj = sum(r.get("marginal_energy_joules", 0.0) for r in valid)
    mean_w = round(statistics.mean(r["mean_gpu_watts"] for r in valid), 2)
    med_tps = round(statistics.median(r["decode_tokens_per_second"] for r in valid if r.get("decode_tokens_per_second")), 2)
    j_tok = round(tot_j / tot_tok, 4)
    mj_tok = round(tot_mj / tot_tok, 4) if idle_watts is not None else None
    return {
        "model": model,
        "size_gb": round(size_bytes / 1e9, 2) if size_bytes else None,
        "measured_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "decode_tokens_per_second": med_tps,
        "mean_gpu_watts": mean_w,
        "idle_gpu_watts": idle_watts,
        "marginal_gpu_watts": round(max(0.0, mean_w - idle_watts), 2) if idle_watts is not None else None,
        "joules_per_token": j_tok,
        "wh_per_1k_tokens": round(j_tok * 1000.0 / 3600.0, 4),
        **({
            "marginal_joules_per_token": mj_tok,
            "marginal_wh_per_1k_tokens": round(mj_tok * 1000.0 / 3600.0, 4),
        } if mj_tok is not None else {}),
        "total_tokens_sampled": tot_tok,
        "runs": runs,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Calibrate hardware Joules/token for local Ollama models.")
    ap.add_argument("--endpoint", required=True)
    ap.add_argument("--power-cmd", required=True)
    ap.add_argument("--gpu-name", default="NVIDIA GPU")
    ap.add_argument("--models", required=True, help="Comma-separated Ollama model tags")
    ap.add_argument("--out", default="hallucination_2026/results/local/energy_calibration.json")
    ap.add_argument("--num-predict", type=int, default=320)
    ap.add_argument("--num-ctx", type=int, default=8192)
    ap.add_argument("--wire", choices=("ollama-chat", "openai-chat"), default="ollama-chat")
    ap.add_argument("--meter", default="GPU power, nvidia-smi", help="What the power command reads, recorded with the figures")
    ap.add_argument("--idle-samples", type=int, default=5, help="One-second idle readings before the first model; use more where the meter covers a whole chip")
    args = ap.parse_args()

    out_path = Path(args.out)
    existing: Dict[str, Any] = {}
    if out_path.exists():
        existing = json.loads(out_path.read_text(encoding="utf-8"))
    by_model: Dict[str, Any] = {m["model"]: m for m in existing.get("models", [])}

    sizes = _ollama_tags_sizes(args.endpoint) if args.wire == "ollama-chat" else {}
    models = [m.strip() for m in args.models.split(",") if m.strip()]

    print(f"[energy-probe] Measuring idle baseline GPU wattage on {args.gpu_name}...")
    idle_w = measure_idle_watts(args.power_cmd, samples=args.idle_samples, interval=1.0)
    print(f"[energy-probe] Idle GPU wattage: {idle_w} W")

    for tag in models:
        print(f"[energy-probe] Probing {tag} ({round(sizes.get(tag, 0)/1e9, 2)} GB)...")
        res = probe_model_energy(
            args.endpoint,
            tag,
            args.power_cmd,
            idle_watts=idle_w,
            size_bytes=sizes.get(tag),
            num_predict=args.num_predict,
            num_ctx=args.num_ctx,
            wire=args.wire,
        )
        by_model[tag] = res
        print(
            f"  -> {tag}: {res.get('mean_gpu_watts')} W @ {res.get('decode_tokens_per_second')} tok/s "
            f"=> {res.get('joules_per_token')} J/tok ({res.get('wh_per_1k_tokens')} Wh/1k tok)"
        )
        payload = {
            "gpu": args.gpu_name,
            "meter": args.meter,
            "idle_gpu_watts": idle_w,
            "idle_samples": args.idle_samples,
            "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "models": list(by_model.values()),
        }
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
