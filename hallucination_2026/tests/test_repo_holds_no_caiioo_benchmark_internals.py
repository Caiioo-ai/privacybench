"""
This repository is public and holds PrivacyBench only.

Caiioo's own benchmarks (the state ladder, Wisdom, the tool scenarios, the local model
catalogue and any score built from them) are designed and scored in a private repository.
Their names are public; their design, weights, inputs and results files are not, and none
of it belongs here. This test fails when a file in the working tree, tracked or not,
refers to them, so the mistake is caught before a commit rather than after a push.

Generic measurement tools (an energy probe, a power sampler) are fine here as long as
they say nothing about how Caiioo combines their output.
"""
from __future__ import annotations

import subprocess
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SELF = Path(__file__).resolve().relative_to(REPO).as_posix()

# Case-insensitive, extended regex. Each names something that exists only in the private repository.
PRIVATE_TERMS = [
    r"local-model-catalog",
    r"state[ _-]?ladder",
    r"caiioo[-_ ]puzzles",
    r"pilot[23]-[ab]\b",
    r"tool[-_ ]?scenarios",
    r"tau2",
    r"wisdom[ _-]?unit",
    r"tokens_per_wisdom",
    r"caiioo (wisdom|intelligence)",
    r"caiioobench",
    r"green[ _-]?score",
    r"efficiency[ _-]?score",
    r"energy[ _-]per[ _-]right[ _-]answer",
    r"quality_trust",
]


def files_naming_private_benchmarks() -> list[str]:
    """Tracked and untracked (not ignored) text files that match any private term."""
    found = subprocess.run(
        ["git", "grep", "--untracked", "-I", "-i", "-l", "-E", "|".join(PRIVATE_TERMS)],
        cwd=REPO,
        capture_output=True,
        text=True,
    )
    # git grep exits 1 when nothing matches; anything else is a failure to search at all.
    if found.returncode not in (0, 1):
        raise RuntimeError(f"git grep failed: {found.stderr.strip()}")
    return sorted(line for line in found.stdout.splitlines() if line and line != SELF)


class RepoHoldsNoCaiiooBenchmarkInternals(unittest.TestCase):
    def test_no_file_refers_to_caiioo_private_benchmarks(self) -> None:
        self.assertEqual(
            files_naming_private_benchmarks(),
            [],
            "These files refer to Caiioo's private benchmarks; that work belongs in the private repository.",
        )


if __name__ == "__main__":
    unittest.main()
