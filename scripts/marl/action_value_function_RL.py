#!/usr/bin/env python3
"""Learn the same MDP's action values from experience with on-policy SARSA.

Run: python scripts/marl/action_value_function_RL.py

The transition and reward functions belong to the simulator, not the agent.
Use Next to choose an action, observe its sampled outcome, and update the
estimate. Previous replays the same experiences; Reset restarts the seeded run.
"""

import matplotlib.pyplot as plt

if __package__:
    from .rl_value_demo import build_figure
else:
    from rl_value_demo import build_figure


if __name__ == "__main__":
    build_figure("action")
    plt.show()
