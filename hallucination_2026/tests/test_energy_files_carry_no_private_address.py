"""This repository is public. An energy calibration names the GPU it was read on, never the machine's address."""
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# RFC 1918 private ranges and the RFC 6598 shared range (100.64.0.0/10) that overlay networks hand out.
PRIVATE_ADDRESS = re.compile(
    r"\b(?:10\.\d{1,3}|192\.168|172\.(?:1[6-9]|2\d|3[01])|100\.(?:6[4-9]|[7-9]\d|1[01]\d|12[0-7]))\.\d{1,3}\.\d{1,3}\b"
)


class TestEnergyFilesCarryNoPrivateAddress(unittest.TestCase):
    def test_calibrations_and_energy_scripts_name_no_private_host(self):
        files = sorted((ROOT / "results" / "local").glob("energy_calibration*.json")) + [
            ROOT / "scripts" / name
            for name in ("measure_local_energy.py", "power_monitor.py", "read_powermetrics_watts.py")
        ]
        self.assertTrue(any(f.suffix == ".json" for f in files), "no calibration file found to check")
        hits = [f"{f.relative_to(ROOT)}: {m.group(0)}" for f in files for m in PRIVATE_ADDRESS.finditer(f.read_text(encoding="utf-8"))]
        self.assertEqual(hits, [])


if __name__ == "__main__":
    unittest.main()
