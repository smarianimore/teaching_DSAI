"""Tests for backward Bellman evaluation and both visual walkthroughs."""

import unittest

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from scripts.marl import action_value_function_exact as action_demo
from scripts.marl import state_value_function_exact as state_demo
from scripts.marl.bellman_chain import BellmanChain


class BellmanChainTests(unittest.TestCase):
    def test_state_values_are_computed_after_successors(self):
        chain = BellmanChain(state_demo.T, state_demo.PI, state_demo.TERMINAL, state_demo.GAMMA)
        self.assertAlmostEqual(chain.state_value("A"), 2.432)
        self.assertEqual([event for event in chain.events if event[0] in ("terminal", "state")],
                         [("terminal", "G"), ("state", "B"), ("state", "C"), ("state", "A")])
        self.assertEqual(chain.values["G"], 0)
        self.assertEqual(chain.values["B"], 2)
        self.assertEqual(chain.values["C"], 1)
        self.assertAlmostEqual(chain.action_values[("A", "a1")], 2.42)
        self.assertAlmostEqual(chain.action_values[("A", "a2")], 2.45)

    def test_action_values_only_compute_reachable_successors(self):
        for action, expected, successors in (
            ("a1", 2.42, [("B", "go"), ("C", "go")]),
            ("a2", 2.45, [("C", "go")]),
        ):
            with self.subTest(action=action):
                chain = BellmanChain(action_demo.T, action_demo.PI,
                                     action_demo.TERMINAL, action_demo.GAMMA)
                self.assertAlmostEqual(chain.action_value("A", action), expected)
                self.assertEqual([target for kind, target in chain.events if kind == "action"],
                                 successors + [("A", action)])
                self.assertEqual(chain.events[0], ("terminal", "G"))

    def test_cycles_are_reported(self):
        chain = BellmanChain({("A", "go"): [("A", 1.0, 1)]},
                             {"A": {"go": 1.0}}, set(), 0.9)
        with self.assertRaisesRegex(ValueError, "acyclic"):
            chain.state_value("A")

    def test_deeper_chain_and_multiple_successor_actions(self):
        transitions = {
            ("A", "go"): [("B", 1.0, 3)],
            ("B", "x"): [("D", 1.0, 1)],
            ("B", "y"): [("G", 1.0, 6)],
            ("D", "go"): [("G", 1.0, 2)],
        }
        policy = {"A": {"go": 1.0}, "B": {"x": 0.25, "y": 0.75}, "D": {"go": 1.0}}
        chain = BellmanChain(transitions, policy, {"G"}, 0.5)
        self.assertAlmostEqual(chain.action_value("A", "go"), 5.5)
        self.assertEqual(chain.values["B"], 5)
        self.assertLess(chain.events.index(("terminal", "G")), chain.events.index(("action", ("D", "go"))))
        self.assertLess(chain.events.index(("action", ("D", "go"))), chain.events.index(("action", ("B", "x"))))
        self.assertLess(chain.events.index(("action", ("B", "y"))), chain.events.index(("state", "B")))
        self.assertLess(chain.events.index(("state", "B")), chain.events.index(("action", ("A", "go"))))

    def test_each_frame_and_switch_render_and_hide_uncomputed_values(self):
        fig, state, render = state_demo.build_figure()
        try:
            for i in range(len(state_demo.steps)):
                state["i"] = i
                render()
                fig.canvas.draw()
                graph_labels = {text.get_text() for text in fig.axes[0].texts}
                for s in ("B", "C", "G"):
                    expected = (f"V({s}) = {state_demo.num(state_demo.V[s])}"
                                if s in state_demo.known_states(i) else f"V({s}) = ?")
                    if i:
                        self.assertIn(expected, graph_labels)
                if state_demo.steps[i]["kind"] == "state":
                    self.assertIn(state_demo.steps[i]["s"], state_demo.known_states(i))
            self.assertEqual(state_demo.known_states(1), set())
        finally:
            plt.close(fig)

        fig, state, render, switch = action_demo.build_figure()
        try:
            for action in ("a1", "a2"):
                self.assertEqual(action_demo.cur_a(), action)
                self.assertEqual(action_demo.known_actions(1), set())
                for i in range(len(action_demo.steps)):
                    state["i"] = i
                    render()
                    fig.canvas.draw()
                    graph_labels = [text.get_text() for text in fig.axes[0].texts]
                    if i:
                        for pair in (("B", "go"), ("C", "go")):
                            expected = (f"Q = {action_demo.num(action_demo.QTAB[pair])}"
                                        if pair in action_demo.known_actions(i) else "Q = ?")
                            self.assertIn(expected, graph_labels)
                switch(None)
                self.assertEqual(state["i"], 0)
        finally:
            plt.close(fig)


if __name__ == "__main__":
    unittest.main()
