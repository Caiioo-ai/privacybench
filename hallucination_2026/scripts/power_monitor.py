"""
Lightweight hardware GPU wattage sampler and trapezoidal energy integrator for local LLM benchmarks.

Works locally (`nvidia-smi ...`) or over SSH (`ssh -o BatchMode=yes ... "nvidia-smi ..."`),
producing exact Joules, Watt-hours, and Joules-per-token metrics for every inference call.
"""
from __future__ import annotations

import re
import shlex
import subprocess
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Tuple


_FLOAT_RE = re.compile(r"[-+]?\d+(?:\.\d+)?")


def parse_watts(output: str) -> Optional[float]:
    """Parse GPU power draw in watts from `nvidia-smi` CSV output (sums multi-GPU lines)."""
    vals: List[float] = []
    for line in output.splitlines():
        s = line.strip()
        if not s:
            continue
        m = _FLOAT_RE.search(s)
        if m:
            v = float(m.group(0))
            if v >= 0.0:
                vals.append(v)
    if not vals:
        return None
    return round(sum(vals), 3)


def query_power_cmd(cmd: str, timeout: float = 4.0) -> Optional[float]:
    """Execute a power-query shell command once and return watts (or None on transient error)."""
    try:
        out = subprocess.check_output(
            shlex.split(cmd),
            stderr=subprocess.DEVNULL,
            timeout=timeout,
        ).decode("utf-8", errors="replace")
        return parse_watts(out)
    except Exception:
        return None


def integrate_watts_interval(
    samples: List[Tuple[float, float]],
    t_start: float,
    t_end: float,
    *,
    idle_watts: Optional[float] = None,
) -> Optional[Dict[str, Any]]:
    """Integrate (timestamp_sec, watts) samples over [t_start, t_end] using trapezoidal rule."""
    if not samples or t_end <= t_start:
        return None

    ordered = sorted(samples, key=lambda x: x[0])
    # Collect samples inside [t_start, t_end] plus immediate bracketing samples
    before = [s for s in ordered if s[0] <= t_start]
    inside = [s for s in ordered if t_start < s[0] < t_end]
    after = [s for s in ordered if s[0] >= t_end]

    def _interp(s1: Tuple[float, float], s2: Tuple[float, float], t: float) -> float:
        dt = s2[0] - s1[0]
        if dt <= 0:
            return s1[1]
        frac = max(0.0, min(1.0, (t - s1[0]) / dt))
        return s1[1] + frac * (s2[1] - s1[1])

    pts: List[Tuple[float, float]] = []
    if before and (inside or after):
        nxt = inside[0] if inside else after[0]
        pts.append((t_start, _interp(before[-1], nxt, t_start)))
    elif inside:
        pts.append((t_start, inside[0][1]))
    elif after:
        pts.append((t_start, after[0][1]))
    elif before:
        pts.append((t_start, before[-1][1]))

    pts.extend(inside)

    if after and (inside or before):
        prv = inside[-1] if inside else before[-1]
        pts.append((t_end, _interp(prv, after[0], t_end)))
    elif inside:
        pts.append((t_end, inside[-1][1]))
    elif before:
        pts.append((t_end, before[-1][1]))
    elif after:
        pts.append((t_end, after[0][1]))

    if len(pts) < 2:
        return None

    joules = 0.0
    marg_joules = 0.0
    for i in range(len(pts) - 1):
        t0, w0 = pts[i]
        t1, w1 = pts[i + 1]
        dt = max(0.0, t1 - t0)
        joules += 0.5 * (w0 + w1) * dt
        if idle_watts is not None:
            mw0 = max(0.0, w0 - idle_watts)
            mw1 = max(0.0, w1 - idle_watts)
            marg_joules += 0.5 * (mw0 + mw1) * dt

    dur = t_end - t_start
    mean_w = joules / dur if dur > 0 else 0.0
    res: Dict[str, Any] = {
        "mean_gpu_watts": round(mean_w, 2),
        "energy_joules": round(joules, 3),
        "energy_wh": round(joules / 3600.0, 6),
        "power_samples": len(inside) + (1 if before else 0) + (1 if after else 0),
    }
    if idle_watts is not None:
        res["idle_gpu_watts"] = round(idle_watts, 2)
        res["marginal_gpu_watts"] = round(marg_joules / dur if dur > 0 else 0.0, 2)
        res["marginal_energy_joules"] = round(marg_joules, 3)
        res["marginal_energy_wh"] = round(marg_joules / 3600.0, 6)
    return res


def energy_per_token_metrics(
    energy: Optional[Dict[str, Any]],
    completion_tokens: int,
) -> Dict[str, Any]:
    """Attach Joules/token and Wh/1k tokens onto an integrated energy dict."""
    if not energy:
        return {}
    out = dict(energy)
    if completion_tokens > 0 and energy.get("energy_joules", 0.0) > 0.0:
        j_tok = energy["energy_joules"] / completion_tokens
        out["joules_per_token"] = round(j_tok, 4)
        out["wh_per_1k_tokens"] = round(j_tok * 1000.0 / 3600.0, 4)
        if "marginal_energy_joules" in energy:
            mj_tok = energy["marginal_energy_joules"] / completion_tokens
            out["marginal_joules_per_token"] = round(mj_tok, 4)
            out["marginal_wh_per_1k_tokens"] = round(mj_tok * 1000.0 / 3600.0, 4)
    return out


class GpuPowerMonitor:
    """Background wattage poller supporting local or SSH `nvidia-smi` queries."""

    def __init__(
        self,
        cmd: str,
        *,
        poll_seconds: float = 1.0,
        idle_watts: Optional[float] = None,
        reader: Optional[Callable[[], Optional[float]]] = None,
    ) -> None:
        self.cmd = cmd
        self.poll_seconds = max(0.2, float(poll_seconds))
        self.idle_watts = idle_watts
        self._reader = reader or (lambda: query_power_cmd(self.cmd))
        self._samples: List[Tuple[float, float]] = []
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def start(self) -> "GpuPowerMonitor":
        if self._thread is not None:
            return self
        # Take one immediate sample so even the first short call has a left bracket.
        w = self._reader()
        if w is not None:
            with self._lock:
                self._samples.append((time.time(), w))
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        return self

    def _loop(self) -> None:
        while not self._stop.wait(self.poll_seconds):
            w = self._reader()
            if w is not None:
                with self._lock:
                    self._samples.append((time.time(), w))

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=self.poll_seconds + 2.0)
            self._thread = None

    def snapshot_interval(self, t_start: float, t_end: float, completion_tokens: int) -> Dict[str, Any]:
        # Take one fresh right-bracket sample if the interval just ended.
        w = self._reader()
        if w is not None:
            with self._lock:
                self._samples.append((time.time(), w))
        with self._lock:
            snap = list(self._samples)
        integrated = integrate_watts_interval(snap, t_start, t_end, idle_watts=self.idle_watts)
        return energy_per_token_metrics(integrated, completion_tokens)
