"""python/01_harvest.py: the single-process lock and the temporary file
name (the November 11, 2026 collision). No network. The harvest is Python
only, so it has no R twin."""
from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def harvest():
    sys.path.insert(0, str(REPO / "python"))
    spec = importlib.util.spec_from_file_location("att_harvest", REPO / "python" / "01_harvest.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_second_lock_is_refused(harvest, tmp_path):
    p = tmp_path / "harvest.lock"
    first = harvest.acquire_lock(p)
    assert first is not None
    assert harvest.acquire_lock(p) is None
    first.close()
    again = harvest.acquire_lock(p)
    assert again is not None
    again.close()


def test_lock_refused_across_processes(harvest, tmp_path):
    p = tmp_path / "harvest.lock"
    held = harvest.acquire_lock(p)
    code = (
        "import fcntl,sys\n"
        f"f=open({str(p)!r},'a')\n"
        "try:\n fcntl.flock(f, fcntl.LOCK_EX|fcntl.LOCK_NB); sys.exit(0)\n"
        "except BlockingIOError:\n sys.exit(4)\n"
    )
    assert subprocess.run([sys.executable, "-I", "-c", code]).returncode == 4
    held.close()
    assert subprocess.run([sys.executable, "-I", "-c", code]).returncode == 0


def test_part_path_is_unique_to_the_process(harvest):
    dest = Path("x/1029800067.json.gz")
    part = harvest.part_path(dest)
    assert part.name == f"1029800067.json.gz.{os.getpid()}.part"
    assert part.parent == dest.parent
