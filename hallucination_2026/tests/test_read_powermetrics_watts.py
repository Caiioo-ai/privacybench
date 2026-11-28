"""
The Mac meter is a log that a root `powermetrics` keeps appending to. A reader that returns the
last line it finds would go on reporting the same watts after powermetrics has stopped, and every
figure measured after that would be a constant times the clock. So a log that has stopped growing
reads as no reading at all.
"""
from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "read_powermetrics_watts.py"
SAMPLE = (
    "*** Sampled system activity (Wed Nov 25 12:00:00 2026 -0800) (503.21ms elapsed) ***\n"
    "CPU Power: 4321 mW\nGPU Power: 20123 mW\nANE Power: 0 mW\nCombined Power (CPU + GPU + ANE): 24444 mW\n"
    "*** Sampled system activity (Wed Nov 25 12:00:01 2026 -0800) (501.80ms elapsed) ***\n"
    "CPU Power: 5000 mW\nGPU Power: 30000 mW\nANE Power: 0 mW\nCombined Power (CPU + GPU + ANE): 35000 mW\n"
)


def read(log: Path) -> str:
    return subprocess.run([sys.executable, str(SCRIPT), str(log)], capture_output=True, text=True).stdout.strip()


class TestReadPowermetricsWatts(unittest.TestCase):
    def test_reads_the_latest_whole_chip_sample_in_watts(self):
        with tempfile.TemporaryDirectory() as d:
            log = Path(d) / "pm.log"
            log.write_text(SAMPLE)
            self.assertEqual(read(log), "35.0")

    def test_reads_a_sample_followed_by_a_long_per_core_block(self):
        # On a 16-core chip a real sample is about 8.1 KB (measured), most of it per-core lines after and before the
        # total; the reader has to look back further than one such sample or it reads nothing between two totals.
        with tempfile.TemporaryDirectory() as d:
            log = Path(d) / "pm.log"
            log.write_text(SAMPLE + "CPU 15 active residency:  67.46% (1260 MHz:   0%)\n" * 400)
            self.assertEqual(read(log), "35.0")

    def test_a_log_that_stopped_growing_is_no_reading(self):
        with tempfile.TemporaryDirectory() as d:
            log = Path(d) / "pm.log"
            log.write_text(SAMPLE)
            old = time.time() - 60
            os.utime(log, (old, old))
            self.assertEqual(read(log), "")

    def test_a_log_with_no_sample_or_no_log_is_no_reading(self):
        with tempfile.TemporaryDirectory() as d:
            log = Path(d) / "pm.log"
            log.write_text("powermetrics starting\n")
            self.assertEqual(read(log), "")
            self.assertEqual(read(Path(d) / "absent.log"), "")


if __name__ == "__main__":
    unittest.main()
