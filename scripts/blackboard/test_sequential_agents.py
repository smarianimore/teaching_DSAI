"""Tests for the sequential producer-consumer example."""

import itertools
from pathlib import Path
import subprocess
import sys
import unittest


SCRIPT = Path(__file__).with_name("sequential_agents.py")
PARTICIPANTS = ("producer", "agent-1", "agent-2", "agent-3")
FINAL_RESULT = (
    "Finished task: Final report: Summary of Key facts about ocean conservation."
)


class SequentialAgentsTest(unittest.TestCase):
    def test_all_join_orders(self):
        for order in itertools.permutations(PARTICIPANTS):
            with self.subTest(order=order):
                run = subprocess.run(
                    [sys.executable, str(SCRIPT), "--join-order", *order],
                    capture_output=True, text=True, timeout=5,
                )
                self.assertEqual(run.returncode, 0, run.stderr)
                lines = run.stdout.splitlines()
                joined = [line.split()[0] for line in lines if " joined;" in line]
                completed = [
                    line.split()[0] for line in lines if " completed:" in line
                ]
                self.assertEqual(joined, list(order))
                self.assertEqual(completed, ["agent-1", "agent-2", "agent-3"])
                self.assertEqual(lines[-1], FINAL_RESULT)

    def test_duplicate_participant_is_rejected(self):
        run = subprocess.run(
            [sys.executable, str(SCRIPT), "--join-order",
             "producer", "agent-1", "agent-1", "agent-3"],
            capture_output=True, text=True, timeout=5,
        )
        self.assertNotEqual(run.returncode, 0)
        self.assertIn("each participant exactly once", run.stderr)


if __name__ == "__main__":
    unittest.main()
