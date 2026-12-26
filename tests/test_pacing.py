import tempfile
import threading
import time
import unittest
from pathlib import Path

from sillage.core import BlindtestError, ballot, collect, read_json, reveal, submit


class TimedClient:
    starts = []
    lock = threading.Lock()

    def __init__(self, provider, timeout):
        type(self).starts = []

    def complete(self, model, prompt, max_tokens, temperature):
        with self.lock:
            self.starts.append(time.monotonic())
        return {"ok": True, "text": "OK"}


class FailingClient(TimedClient):
    def complete(self, *args):
        super().complete(*args)
        return {"ok": False, "error": "http_502"}


class PacingTests(unittest.TestCase):
    def test_global_pacing_applies_across_workers(self):
        with tempfile.TemporaryDirectory() as root:
            collect(Path(root)/"run", {}, [{"id": "a/x"}],
                    [{"id": str(i), "text": "hi"} for i in range(6)],
                    workers=3, min_interval=0.025, client_factory=TimedClient, progress=lambda s: None)
        starts = sorted(TimedClient.starts)
        self.assertEqual(len(starts), 6)
        self.assertTrue(all(b-a >= 0.020 for a, b in zip(starts, starts[1:])))

    def test_immediate_failures_cannot_drain_the_dispatch_queue(self):
        with tempfile.TemporaryDirectory() as root:
            run = Path(root)/"run"
            manifest = collect(run, {}, [{"id": "a/x"}],
                               [{"id": str(i), "text": "hi"} for i in range(100)],
                               workers=3, fail_fast=1, client_factory=FailingClient,
                               progress=lambda s: None)
            self.assertLessEqual(manifest["attempted_requests"], 3)
            self.assertEqual(manifest["attempted_requests"], len(FailingClient.starts))
            guesses = dict(ballot(run), reviewer="test", method="fixture")
            submit(run, guesses)
            report = reveal(run)
            self.assertEqual(report["planned_requests"], 100)
            self.assertEqual(report["overall_model_accuracy"], 0)
            self.assertEqual(report["request_success_rate"], 0)
            self.assertIsNone(report["model_accuracy"])
            self.assertFalse((run/"private/results.jsonl").exists())
            self.assertEqual(len(read_json(run/"private/data.json")["results"]), 100)

    def test_invalid_plan_rejected_before_any_collection(self):
        with tempfile.TemporaryDirectory() as root:
            run = Path(root)/"run"
            for options in [dict(workers=17), dict(timeout=float("inf")),
                            dict(min_interval=float("nan")), dict(temperature=float("nan"))]:
                with self.subTest(options=options), self.assertRaises(BlindtestError):
                    collect(run, {}, [{"id": "a/x"}], [{"id": "p", "text": "hi"}],
                            client_factory=TimedClient, **options)
                self.assertFalse(run.exists())

    def test_interruption_preserves_unscorable_state(self):
        def stop(_):
            raise KeyboardInterrupt

        with tempfile.TemporaryDirectory() as root:
            run = Path(root)/"run"
            with self.assertRaises(KeyboardInterrupt):
                collect(run, {}, [{"id": "a/x"}], [{"id": "p", "text": "hi"}],
                        client_factory=TimedClient, progress=stop)
            self.assertEqual(read_json(run/"manifest.json")["state"], "collecting")
            self.assertFalse((run/"blind.json").exists())
            with self.assertRaises(BlindtestError):
                ballot(run)

    def test_failure_stop_preserves_full_plan(self):
        with tempfile.TemporaryDirectory() as root:
            run = Path(root)/"run"
            result = collect(run, {}, [{"id": "a/x"}],
                             [{"id": str(i), "text": "hi"} for i in range(20)],
                             workers=2, min_interval=0.01, fail_fast=2,
                             client_factory=FailingClient, progress=lambda s: None)
            self.assertTrue(result["stopped_after_errors"])
            self.assertLess(result["attempted_requests"], 20)
            self.assertEqual(result["planned_requests"], 20)
            public = read_json(run/"blind.json")
            self.assertEqual(len(public["endpoints"][0]["samples"]), 20)
            self.assertTrue(all(not s["ok"] for s in public["endpoints"][0]["samples"]))


if __name__ == "__main__":
    unittest.main()
