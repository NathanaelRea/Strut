"""One heavy benchmark at a time across every worktree on this machine.

Agents in different worktrees otherwise stack mega-tall runs, A/B sweeps and GPU
jobs, which runs the machine out of RAM and skews every timing. Wrap a script's
entry point in ``heavy_job("name")``; it takes ``<cache>/heavy.lock`` and waits
while another job holds it. Child processes inherit ``STRUT_HEAVY_LOCK_HELD`` and
skip the lock, so a locked script can call other locked scripts.
"""

from __future__ import annotations

import fcntl
import os
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

HELD_ENV = "STRUT_HEAVY_LOCK_HELD"


def cache_root() -> Path:
    explicit = os.environ.get("STRUT_CACHE_DIR")
    if explicit:
        return Path(explicit).expanduser()
    xdg = os.environ.get("XDG_CACHE_HOME")
    base = Path(xdg).expanduser() if xdg else Path.home() / ".cache"
    return base / "strut"


@contextmanager
def heavy_job(name: str, *, wait: bool = True) -> Iterator[None]:
    """Hold the machine-wide heavy-job lock for the duration of the block.

    With ``wait=False`` this raises ``BlockingIOError`` when another job holds it.
    Set STRUT_HEAVY_LOCK=0 to skip the lock (CI runners, which run one job anyway).
    """
    if os.environ.get(HELD_ENV) or os.environ.get("STRUT_HEAVY_LOCK") == "0":
        yield
        return
    path = cache_root() / "heavy.lock"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            if not wait:
                raise
            lock.seek(0)
            holder = lock.read().strip() or "another job"
            print(f"heavy_lock: waiting for {holder}", file=sys.stderr, flush=True)
            started = time.monotonic()
            fcntl.flock(lock, fcntl.LOCK_EX)
            print(
                f"heavy_lock: got the lock after {time.monotonic() - started:.0f} s",
                file=sys.stderr,
                flush=True,
            )
        lock.seek(0)
        lock.truncate()
        lock.write(f"{name} (pid {os.getpid()}, cwd {os.getcwd()})\n")
        lock.flush()
        os.environ[HELD_ENV] = name
        try:
            yield
        finally:
            del os.environ[HELD_ENV]
            lock.seek(0)
            lock.truncate()
