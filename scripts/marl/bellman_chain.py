"""Exact backward Bellman evaluation for a finite, acyclic MDP."""


class BellmanChain:
    """Compute each value only after its successor values have been computed."""

    def __init__(self, transitions, policy, terminal, gamma):
        self.transitions = transitions
        self.policy = policy
        self.terminal = terminal
        self.gamma = gamma
        self.values = {}
        self.action_values = {}
        self.events = []
        self._visiting = set()

    def state_value(self, state):
        if state in self.values:
            return self.values[state]
        if state in self._visiting:
            raise ValueError(f"Backward evaluation requires an acyclic MDP; cycle at {state}")
        if state in self.terminal:
            self.values[state] = 0.0
            self.events.append(("terminal", state))
            return 0.0

        self._visiting.add(state)
        try:
            value = sum(prob * self.action_value(state, action)
                        for action, prob in self.policy[state].items())
        finally:
            self._visiting.remove(state)
        self.values[state] = value
        self.events.append(("state", state))
        return value

    def action_value(self, state, action):
        key = (state, action)
        if key not in self.action_values:
            value = sum(prob * (reward + self.gamma * self.state_value(next_state))
                        for next_state, prob, reward in self.transitions[key])
            self.action_values[key] = value
            self.events.append(("action", key))
        return self.action_values[key]
