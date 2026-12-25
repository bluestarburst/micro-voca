"""Tell a training run that is still going from one that has died.

``tiny_voca.train`` holds an operating-system lock on ``<run>/run.lock`` for as
long as the process lives. The system releases it however the process ends (a
CUDA error, a kill, a reboot), so the lock cannot go stale and no process id has
to be trusted. A watcher asks whether the lock is held.
"""

from __future__ import annotations

import os
import time
from pathlib import Path

LOCK_NAME = "run.lock"

if os.name == "nt":
    import msvcrt

    def _try_lock(handle) -> bool:
        handle.seek(0)
        try:
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        except PermissionError:
            return False
        return True
else:
    import fcntl

    def _try_lock(handle) -> bool:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return False
        return True


class TrainingStopped(RuntimeError):
    """The training process is gone and the run is not finished."""


def hold(run: Path, wait: float = 5.0):
    """Lock ``run`` until the returned file is closed or this process ends.

    Retries for ``wait`` seconds, because a watcher holds the lock for a moment
    while it looks. After that another training process owns the directory.
    """
    run = Path(run)
    run.mkdir(parents=True, exist_ok=True)
    handle = open(run / LOCK_NAME, "a+b")
    deadline = time.monotonic() + wait
    while not _try_lock(handle):
        if time.monotonic() >= deadline:
            handle.close()
            raise RuntimeError(f"another training process is already writing to {run}")
        time.sleep(0.1)
    return handle


def is_running(run: Path) -> bool:
    """Whether a live process holds the lock on ``run``."""
    try:
        handle = open(Path(run) / LOCK_NAME, "r+b")
    except FileNotFoundError:
        return False
    with handle:    # closing the file also releases the lock when we got it
        return not _try_lock(handle)


def wait_until_finished(run: Path, finished, report=None, poll: float = 300.0, start_grace: float = 900.0,
                        sleep=time.sleep, clock=time.monotonic) -> None:
    """Return once ``finished()`` is true; raise ``TrainingStopped`` if training ends first.

    ``start_grace`` is how long the run may take to appear, for a watcher that
    was started before the training process.
    """
    seen, begin = False, clock()
    while not finished():
        if report:
            report()
        if is_running(run):
            seen = True
        elif finished():    # it wrote its last files and exited after the check above
            return
        elif seen or clock() - begin >= start_grace:
            what = "the training process ended before the run was finished" if seen else "no training process was found"
            raise TrainingStopped(f"{run}: {what}. Check its log, then continue with --resume {Path(run) / 'last.pt'}")
        sleep(poll if seen else min(poll, 30.0))
