import time
import unittest

from wasm_executor import Supervisor


def sample_worker(channel):
    channel.send(("ready", None))
    while True:
        if channel.recv() == "wait":
            time.sleep(10)
        channel.send(("result", 42))


def unavailable_worker(channel):
    channel.send(("error", "missing runtime"))


class SupervisorTests(unittest.TestCase):
    def test_wall_timeout_restarts_worker_for_next_case(self):
        worker = Supervisor(worker=sample_worker, timeout=0.5)
        self.addCleanup(worker.close)
        self.assertEqual(worker.run("wait"), 25)
        self.assertEqual(worker.run("quick"), 42)

    def test_runtime_startup_error_is_not_scored(self):
        worker = Supervisor(worker=unavailable_worker)
        self.addCleanup(worker.close)
        with self.assertRaisesRegex(RuntimeError, "missing runtime"):
            worker.run("quick")
