import os
import signal
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from tiny_voca.runlock import LOCK_NAME, TrainingStopped, hold, is_running, wait_until_finished

HOLDER = """
import os, sys, time
from tiny_voca.runlock import hold
lock = hold(sys.argv[1])
print(os.getpid(), flush=True)
time.sleep(60)
"""


class RunLockTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.run_dir = Path(directory.name) / "run"

    def start_training(self):
        process = subprocess.Popen([sys.executable, "-c", HOLDER, str(self.run_dir)], stdout=subprocess.PIPE, text=True)
        self.addCleanup(process.stdout.close)
        self.addCleanup(process.wait)
        self.addCleanup(process.kill)
        # A Windows virtual environment starts Python through a launcher, so the process
        # that holds the lock may be a child of the one started here. Kill that one.
        holder = int(process.stdout.readline())

        def crash():
            os.kill(holder, signal.SIGTERM)
            process.wait()
        return crash

    def test_a_killed_process_stops_running_although_its_lock_file_stays(self):
        self.assertFalse(is_running(self.run_dir))
        crash = self.start_training()
        self.assertTrue(is_running(self.run_dir))
        with self.assertRaisesRegex(RuntimeError, "already writing"):
            hold(self.run_dir, wait=0)
        crash()
        self.assertTrue((self.run_dir / LOCK_NAME).exists())
        self.assertFalse(is_running(self.run_dir))
        hold(self.run_dir).close()    # a resumed run can take over

    def test_watcher_reports_a_crash_at_the_next_poll(self):
        crash, polls = self.start_training(), []

        def sleep(seconds):
            polls.append(seconds)
            crash()
        with self.assertRaisesRegex(TrainingStopped, "ended before the run was finished.*--resume"):
            wait_until_finished(self.run_dir, lambda: False, sleep=sleep)
        self.assertEqual(polls, [300.0])

    def test_watcher_returns_when_training_finishes_between_two_checks(self):
        answers = iter([False, True])    # done just after the first look, and already exited
        wait_until_finished(self.run_dir, lambda: next(answers), sleep=self.fail)

    def test_watcher_waits_for_a_run_that_has_not_started_but_not_forever(self):
        now = [0.0]

        def sleep(seconds):
            now[0] += seconds
        with self.assertRaisesRegex(TrainingStopped, "no training process was found"):
            wait_until_finished(self.run_dir, lambda: False, start_grace=120, sleep=sleep, clock=lambda: now[0])
        self.assertEqual(now[0], 120)


if __name__ == "__main__":
    unittest.main()
