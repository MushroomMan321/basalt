"""Unit tests for serve.loopcd zero-LoRA runtime reasoning loop detection and interventions."""
from __future__ import annotations

import unittest

from serve.loopcd import LoopCDConfig, LoopCDDetector


class LoopCDTests(unittest.TestCase):
    def test_short_cycle_warm_in_and_trigger(self) -> None:
        cfg = LoopCDConfig(mode="wrap", short_max_period=8, short_min_run=32, short_warm_in=16)
        det = LoopCDDetector(cfg)
        hit = None
        for idx in range(60):
            tid = 100 + (idx % 2)
            hit = det.push(tid, piece="ab"[idx % 2])
            if hit is not None:
                break
        self.assertIsNotNone(hit)
        self.assertEqual(hit.detector, "short_cycle")
        self.assertEqual(hit.period, 2)
        self.assertEqual(hit.action, "wrap")
        self.assertEqual(hit.at_reasoning_token, 50)

    def test_long_cycle_and_reflect_fallback(self) -> None:
        cfg = LoopCDConfig(
            mode="reflect",
            short_min_run=500,
            long_gram=8,
            long_min_period=9,
            long_min_repeat=24,
            ngram_warm_in_tokens=5000,
            max_reflects=1,
        )
        det = LoopCDDetector(cfg)
        block = list(range(1000, 1024))
        ev1 = None
        for i in range(80):
            ev1 = det.push(block[i % len(block)], piece="x ")
            if ev1 is not None:
                break
        self.assertIsNotNone(ev1)
        self.assertEqual(ev1.detector, "long_cycle")
        self.assertEqual(ev1.period, 24)
        self.assertEqual(ev1.action, "reflect")

        det.reset_after_reflect()
        ev2 = None
        for i in range(80):
            ev2 = det.push(block[i % len(block)], piece="x ")
            if ev2 is not None:
                break
        self.assertIsNotNone(ev2)
        self.assertEqual(ev2.action, "wrap")


if __name__ == "__main__":
    unittest.main()
