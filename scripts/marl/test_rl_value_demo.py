"""Tests for the model-free value-learning walkthroughs."""

import unittest

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from scripts.marl import action_value_function_exact as exact_action
from scripts.marl import state_value_function_exact as exact_state
from scripts.marl import rl_value_demo as rl


class LearningDemoTests(unittest.TestCase):
    def test_environment_matches_both_exact_examples(self):
        env = rl.Environment(rl.random.Random(1))
        self.assertEqual(env._transitions, exact_state.T)
        self.assertEqual(env._transitions, exact_action.T)
        self.assertEqual(rl.POLICY, exact_state.PI)
        self.assertEqual(rl.POLICY, exact_action.PI)
        self.assertEqual(rl.GAMMA, exact_state.GAMMA)
        self.assertEqual(rl.GAMMA, exact_action.GAMMA)

    def test_update_happens_only_after_observation(self):
        for mode in ("state", "action"):
            with self.subTest(mode=mode):
                demo = rl.LearningDemo(mode)
                demo.choose_action = lambda state: {"A": "a1", "B": "go"}[state]
                demo.env.step = lambda state, action: ("B", 1, False)
                if mode == "state":
                    demo.values["B"] = 2
                    key = "A"
                else:
                    demo.values[("B", "go")] = 2
                    key = ("A", "a1")
                demo.advance()
                self.assertEqual(demo.phase, "choose")
                self.assertEqual(demo.values[key], 0)
                demo.advance()
                self.assertEqual(demo.phase, "observe")
                self.assertEqual(demo.values[key], 0)
                self.assertEqual(demo.next_action, "go")
                demo.advance()
                self.assertEqual(demo.phase, "update")
                self.assertAlmostEqual(demo.values[key], 0.2 * (1 + 0.9 * 2))
                demo.advance()
                self.assertEqual((demo.state, demo.action, demo.phase), ("B", "go", "choose"))

    def test_terminal_update_and_retained_values_across_episodes(self):
        for mode in ("state", "action"):
            with self.subTest(mode=mode):
                demo = rl.LearningDemo(mode)
                demo.choose_action = lambda state: "a2"
                demo.env.step = lambda state, action: ("G", 5, True)
                key = "A" if mode == "state" else ("A", "a2")
                demo.advance()
                demo.advance()
                self.assertIsNone(demo.next_action)
                demo.advance()
                self.assertEqual(demo.values[key], 1)
                self.assertEqual(demo.update[2], 0)
                demo.advance()
                self.assertEqual((demo.phase, demo.episode, demo.state), ("start", 2, "A"))
                self.assertEqual(demo.values[key], 1)

    def test_same_samples_for_state_and_action_walkthroughs(self):
        state = rl.LearningDemo("state")
        action = rl.LearningDemo("action")
        for _ in range(150):
            state.advance()
            action.advance()
            self.assertEqual(state.phase, action.phase)
            self.assertEqual(state.observation, action.observation)
            self.assertEqual((state.state, state.action, state.next_action),
                             (action.state, action.action, action.next_action))

    def test_navigation_replays_and_reset_restarts(self):
        for mode in ("state", "action"):
            with self.subTest(mode=mode):
                fig, history, position, go, reset = rl.build_figure(mode)
                try:
                    for _ in range(12):
                        go(1)
                        fig.canvas.draw()
                    original = [(d.phase, d.observation, d.values.copy()) for d in history]
                    go(-5)
                    for _ in range(5):
                        go(1)
                    self.assertEqual(original, [(d.phase, d.observation, d.values) for d in history])
                    self.assertEqual(position["i"], 12)
                    reset(None)
                    self.assertEqual(position["i"], 0)
                    self.assertEqual(len(history), 1)
                    for _ in range(12):
                        go(1)
                    self.assertEqual(original, [(d.phase, d.observation, d.values) for d in history])
                finally:
                    plt.close(fig)

    def test_invalid_configuration(self):
        with self.assertRaises(ValueError):
            rl.LearningDemo("unknown")
        with self.assertRaises(ValueError):
            rl.LearningDemo("state", alpha=0)


if __name__ == "__main__":
    unittest.main()
