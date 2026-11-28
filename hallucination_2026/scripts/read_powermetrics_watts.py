#!/usr/bin/env python3
"""
Print the latest whole-chip power reading, in watts, from a log that `powermetrics` is appending to:

  sudo powermetrics -i 500 --samplers cpu_power,gpu_power -o /tmp/powermetrics.log   (someone with root starts it)
  python3 read_powermetrics_watts.py /tmp/powermetrics.log

"Combined Power (CPU + GPU + ANE)" is the Apple silicon chip as a whole, in milliwatts. Prints nothing when
there is no sample or the log has stopped growing, so a meter that died is a missing reading and not a
constant one.
"""
from __future__ import annotations

import re
import sys
import time
from pathlib import Path

COMBINED = re.compile(r"^Combined Power \(CPU \+ GPU \+ ANE\):\s*([\d.]+)\s*mW", flags=re.MULTILINE)
# powermetrics writes a sample every interval; several missed intervals mean it is no longer running.
STALE_AFTER_SECONDS = 5.0
# One sample on a 16-core chip is about 8 KB; look back over several so a total is always in view.
TAIL_BYTES = 65536


def latest_watts(log: Path, now: float) -> float | None:
    if not log.is_file() or now - log.stat().st_mtime > STALE_AFTER_SECONDS:
        return None
    with log.open("rb") as handle:
        handle.seek(0, 2)
        handle.seek(max(0, handle.tell() - TAIL_BYTES))
        tail = handle.read().decode("utf-8", errors="replace")
    samples = COMBINED.findall(tail)
    return float(samples[-1]) / 1000.0 if samples else None


if __name__ == "__main__":
    watts = latest_watts(Path(sys.argv[1]), time.time())
    if watts is not None:
        print(round(watts, 3))
