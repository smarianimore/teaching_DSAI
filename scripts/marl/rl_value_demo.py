"""Shared model-free policy-evaluation demonstration and visualization."""

import copy
import random

import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, Rectangle
from matplotlib.widgets import Button


GAMMA = 0.9
ALPHA = 0.2
STATES = ("A", "B", "C", "G")
TERMINAL = {"G"}
POLICY = {
    "A": {"a1": 0.6, "a2": 0.4},
    "B": {"go": 1.0},
    "C": {"go": 1.0},
}
POS = {"A": (0, 0), "B": (4, 1.8), "C": (4, 0), "G": (8, 0)}
ACTION_POS = {("A", "a1"): (1.9, 1.2), ("A", "a2"): (1.9, -1.3),
              ("B", "go"): (6.0, 1.5), ("C", "go"): (6.0, 0.0)}


class Environment:
    """The simulator owns the model; the learner only receives sampled outcomes."""

    def __init__(self, rng):
        self.rng = rng
        self._transitions = {
            ("A", "a1"): [("B", 0.8, 1), ("C", 0.2, 0)],
            ("A", "a2"): [("C", 0.5, -1), ("G", 0.5, 5)],
            ("B", "go"): [("G", 1.0, 2)],
            ("C", "go"): [("G", 1.0, 1)],
        }

    def step(self, state, action):
        outcomes = self._transitions[(state, action)]
        next_state, _, reward = self.rng.choices(
            outcomes, weights=[p for _, p, _ in outcomes], k=1
        )[0]
        return next_state, reward, next_state in TERMINAL


class LearningDemo:
    """One sampled interaction at a time: choose, observe, then update."""

    def __init__(self, mode, seed=7, alpha=ALPHA, gamma=GAMMA):
        if mode not in ("state", "action"):
            raise ValueError(f"Unknown value type: {mode}")
        if not 0 < alpha <= 1 or not 0 <= gamma <= 1:
            raise ValueError("alpha must be in (0, 1] and gamma in [0, 1]")
        self.mode, self.alpha, self.gamma = mode, alpha, gamma
        self.rng = random.Random(seed)
        self.env = Environment(self.rng)
        self.values = ({s: 0.0 for s in STATES} if mode == "state" else
                       {(s, a): 0.0 for s in POLICY for a in POLICY[s]})
        self.phase = "start"
        self.state = "A"
        self.action = None
        self.next_action = None
        self.observation = None
        self.update = None
        self.seen = set()
        self.episode = 1
        self.updates = 0

    def choose_action(self, state):
        actions = POLICY[state]
        return self.rng.choices(list(actions), weights=list(actions.values()), k=1)[0]

    def advance(self):
        if self.phase == "start":
            self.action = self.choose_action(self.state)
            self.phase = "choose"
        elif self.phase == "choose":
            next_state, reward, done = self.env.step(self.state, self.action)
            self.next_action = None if done else self.choose_action(next_state)
            self.observation = (self.state, self.action, reward, next_state, done)
            self.seen.add((self.state, self.action, next_state, reward))
            self.phase = "observe"
        elif self.phase == "observe":
            state, action, reward, next_state, done = self.observation
            key = state if self.mode == "state" else (state, action)
            next_key = next_state if self.mode == "state" else (next_state, self.next_action)
            future = 0.0 if done else self.values[next_key]
            old = self.values[key]
            target = reward + self.gamma * future
            new = old + self.alpha * (target - old)
            self.values[key] = new
            self.update = (key, old, future, target, new)
            self.updates += 1
            self.phase = "update"
        elif self.phase == "update":
            _, _, _, next_state, done = self.observation
            self.observation = None
            self.update = None
            if done:
                self.episode += 1
                self.state = "A"
                self.action = None
                self.next_action = None
                self.phase = "start"
            else:
                self.state = next_state
                self.action = self.next_action
                self.next_action = None
                self.phase = "choose"


def _arrow(ax, start, end, color, dashed=False):
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=13,
                                 shrinkA=20, shrinkB=20, color=color, lw=1.6,
                                 linestyle="--" if dashed else "-", zorder=1))


def _robot(ax, xy):
    """Draw a small vector robot without depending on an emoji font."""
    x, y = xy
    ax.add_patch(Rectangle((x - 0.22, y + 0.52), 0.44, 0.32,
                           fc="#5bc0eb", ec="#143b53", lw=1.5, zorder=10))
    ax.add_patch(Rectangle((x - 0.18, y + 0.87), 0.36, 0.25,
                           fc="#bfeeff", ec="#143b53", lw=1.5, zorder=10))
    ax.plot([x - 0.09, x + 0.09], [y + 1.0, y + 1.0], "o",
            color="#143b53", ms=3, zorder=11)
    ax.plot([x, x], [y + 1.12, y + 1.22], color="#143b53", lw=1.5, zorder=10)


def draw_graph(ax, demo):
    ax.clear()
    ax.set_xlim(-1.3, 9.2)
    ax.set_ylim(-2.7, 3.3)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title("Agent and sampled transitions", fontsize=14, fontweight="bold")
    for (s, a), pos in ACTION_POS.items():
        _arrow(ax, POS[s], pos, "#1f77b4")
        x, y = pos
        ax.plot(x, y, "s", color="#1f77b4", ms=10, zorder=3)
        ax.text(x, y + 0.3, f"{a}  (π={POLICY[s][a]:g})",
                color="#1f77b4", ha="center", fontsize=10)
        if demo.mode == "action":
            ax.text(x, y - 0.37, f"Q̂={demo.values[(s, a)]:.2f}",
                    ha="center", fontsize=10, color="#8e44ad")

    for s, a, sp, reward in sorted(demo.seen):
        _arrow(ax, ACTION_POS[(s, a)], POS[sp], "#e07b00")
    if demo.observation:
        s, a, reward, sp, _ = demo.observation
        _arrow(ax, ACTION_POS[(s, a)], POS[sp], "#d62728")

    for s, (x, y) in POS.items():
        ax.add_patch(Circle((x, y), 0.45, fc="#eef3fb", ec="#222", lw=1.5, zorder=2))
        if s in TERMINAL:
            ax.add_patch(Circle((x, y), 0.36, fill=False, ec="#222", zorder=2))
        ax.text(x, y, s, ha="center", va="center", fontsize=15, fontweight="bold", zorder=3)
        if demo.mode == "state":
            ax.text(x, y - 0.75, f"V̂({s})={demo.values[s]:.2f}",
                    ha="center", color="#8e44ad", fontsize=10)

    if demo.phase in ("observe", "update"):
        robot_position = POS[demo.observation[3]]
    elif demo.phase == "choose":
        robot_position = ACTION_POS[(demo.state, demo.action)]
    else:
        robot_position = POS[demo.state]
    _robot(ax, robot_position)
    ax.text(-1.2, -2.35, "Blue: known policy   |   Orange: observed   |   Red: latest outcome",
            fontsize=9.5, color="#555")
    ax.text(-1.2, -2.65, "Probabilities and unobserved transitions/rewards are hidden.",
            fontsize=9.5, color="#555")


def _value_name(demo, key):
    return f"V̂({key})" if demo.mode == "state" else f"Q̂({key[0]},{key[1]})"


def draw_panel(ax, demo):
    ax.clear()
    ax.axis("off")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    name = "TD(0) state-value learning" if demo.mode == "state" else "SARSA action-value learning"
    ax.text(0.02, 0.96, name, fontsize=15, fontweight="bold", va="top")
    formula = (r"$\hat V(s) \leftarrow \hat V(s)+\alpha[r+\gamma\hat V(s')-\hat V(s)]$"
               if demo.mode == "state" else
               r"$\hat Q(s,a) \leftarrow \hat Q(s,a)+\alpha[r+\gamma\hat Q(s',a')-\hat Q(s,a)]$")
    ax.text(0.02, 0.87, formula, fontsize=14, va="top")
    ax.text(0.02, 0.78, f"Fixed policy π   |   α = {demo.alpha:g}   |   γ = {demo.gamma:g}",
            fontsize=11, color="#555", va="top")
    ax.text(0.02, 0.71, f"Episode {demo.episode}   |   Updates {demo.updates}",
            fontsize=11, fontweight="bold", va="top")
    ax.axhline(0.66, color="#bbb", lw=1)

    if demo.phase == "start":
        lines = ["Start in A. Estimates begin at zero; nonterminal values are guesses."
                 if demo.episode == 1 else "A new episode starts in A. Learned estimates are retained.",
                 "Next: sample an action from the known policy π.",
                 "The environment's transition and reward functions are unknown to the agent."]
    elif demo.phase == "choose":
        lines = [f"ACT: the agent chooses {demo.action} in state {demo.state} using π.",
                 "The robot is at the chosen action. No outcome has been observed yet.",
                 "Next: execute the action and observe the next state and reward."]
    elif demo.phase == "observe":
        s, a, reward, sp, done = demo.observation
        lines = [f"OBSERVE: ({s}, {a}) → {sp}, reward = {reward:+g}.",
                 "The robot moves to the sampled successor; no value has been updated yet."]
        if done:
            lines.append("G is terminal: the future-value contribution is zero.")
        elif demo.mode == "action":
            lines.append(f"Sample next action {demo.next_action} from π in {sp}; SARSA uses it.")
        else:
            lines.append(f"The next action {demo.next_action} is sampled from π in {sp}.")
        lines.append("Next: update using this single experience, not a model expectation.")
    else:
        s, a, reward, sp, done = demo.observation
        key, old, future, target, new = demo.update
        future_name = ("0 (terminal)" if done else
                       _value_name(demo, sp if demo.mode == "state" else (sp, demo.next_action)))
        lines = [f"UPDATE: {_value_name(demo, key)} from the observed ({s}, {a}, {reward:+g}, {sp}).",
                 f"Future estimate: {future_name} = {future:.3f}.",
                 f"Sample target = {reward:g} + {demo.gamma:g} × {future:.3f} = {target:.3f}.",
                 f"{_value_name(demo, key)} ← {old:.3f} + {demo.alpha:g} × "
                 f"({target:.3f} − {old:.3f}) = {new:.3f}.",
                 "Next: " + ("start another episode." if done else "take the sampled next action.")]
    for i, line in enumerate(lines):
        ax.text(0.02, 0.60 - i * 0.085, line, fontsize=11, va="top", wrap=True,
                color="#222")
    ax.text(0.02, 0.09, "Revisits propagate later successor learning back to earlier estimates.",
            fontsize=10, color="#666", va="bottom")
    ax.text(0.02, 0.04, "Constant α makes estimates fluctuate; they are not exact values.",
            fontsize=10, color="#666", va="bottom")


def build_figure(mode, seed=7):
    """Build an interactive walkthrough; Previous replays recorded experiences."""
    demo = LearningDemo(mode, seed)
    history = [copy.deepcopy(demo)]
    position = {"i": 0}
    fig = plt.figure(figsize=(15, 8))
    if getattr(fig.canvas, "manager", None):
        fig.canvas.manager.set_window_title("Model-free value learning")
    ax_g = fig.add_axes([0.02, 0.19, 0.49, 0.76])
    ax_p = fig.add_axes([0.53, 0.19, 0.45, 0.76])
    ax_prev = fig.add_axes([0.28, 0.035, 0.13, 0.06])
    ax_next = fig.add_axes([0.43, 0.035, 0.13, 0.06])
    ax_reset = fig.add_axes([0.58, 0.035, 0.13, 0.06])
    prev, next_button, reset_button = Button(ax_prev, "◀ Previous"), Button(ax_next, "Next ▶"), Button(ax_reset, "Reset")
    counter = fig.text(0.5, 0.13, "", ha="center", color="#555")

    def render():
        current = history[position["i"]]
        draw_graph(ax_g, current)
        draw_panel(ax_p, current)
        counter.set_text(f"Step {position['i'] + 1}  |  ← / → navigate; Home returns to start")
        prev.label.set_color("#aaa" if position["i"] == 0 else "black")
        fig.canvas.draw_idle()

    def go(delta):
        if delta > 0 and position["i"] == len(history) - 1:
            new = copy.deepcopy(history[-1])
            new.advance()
            history.append(new)
        position["i"] = max(0, min(len(history) - 1, position["i"] + delta))
        render()

    def reset(_event):
        history[:] = [LearningDemo(mode, seed)]
        position["i"] = 0
        render()

    prev.on_clicked(lambda _event: go(-1))
    next_button.on_clicked(lambda _event: go(1))
    reset_button.on_clicked(reset)

    def on_key(event):
        if event.key in ("right", "n", " "):
            go(1)
        elif event.key in ("left", "p", "backspace"):
            go(-1)
        elif event.key == "home":
            go(-position["i"])

    fig.canvas.mpl_connect("key_press_event", on_key)
    fig.canvas.mpl_connect("resize_event", lambda _event: render())
    fig._widgets = (prev, next_button, reset_button)
    render()
    return fig, history, position, go, reset
