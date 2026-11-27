#!/usr/bin/env python3
"""Learn the same MDP's state values from experience with on-policy TD(0).

Run: python scripts/marl/state_value_function_RL.py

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
    build_figure("state")
    plt.show()
