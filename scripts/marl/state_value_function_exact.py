#!/usr/bin/env python3
"""
Step-by-step visual explanation of the state-value function (Bellman expectation equation).

    V^pi(s) = sum_a pi(a|s) * sum_s' P(s'|s,a) * [ R(s,a,s') + gamma * V^pi(s') ]

The example is acyclic, so values can be computed backwards from the terminal
state. Cyclic MDPs instead require solving coupled equations or iterative
policy evaluation.

What you see
  * left  : the graph of a small MDP (states = circles, actions = small squares,
            probabilistic transitions labelled with probability p and reward r)
  * right : the general formula (colour-coded) and, below it, an *instance* of the
            formula that is built up step by step with the real numbers of the MDP
  * bottom: explanation of the current step + "Previous" / "Next" buttons
            (keyboard: <- / -> arrows, Home)

Requirements:  pip install matplotlib
Run         :  python scripts/marl/state_value_function_exact.py
"""

import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, Rectangle
from matplotlib.widgets import Button

if __package__:
    from .bellman_chain import BellmanChain
else:
    from bellman_chain import BellmanChain

# --------------------------------------------------------------------------- #
# 1. The MDP (edit freely: everything on screen is derived from these tables)  #
# --------------------------------------------------------------------------- #
GAMMA = 0.9
STATES = ["A", "B", "C", "G"]
TERMINAL = {"G"}
FOCUS = "A"                       # the state whose value we compute

# (state, action) -> list of (next_state, probability, reward)
T = {
    ("A", "a1"): [("B", 0.8, 1), ("C", 0.2, 0)],      # "safe" action
    ("A", "a2"): [("C", 0.5, -1), ("G", 0.5, 5)],     # "risky" action
    ("B", "go"): [("G", 1.0, 2)],
    ("C", "go"): [("G", 1.0, 1)],
}
# policy pi(a|s)
PI = {
    "A": {"a1": 0.6, "a2": 0.4},
    "B": {"go": 1.0},
    "C": {"go": 1.0},
}
# layout (data coordinates)
POS = {"A": (0, 0), "B": (4, 1.8), "C": (4, 0), "G": (8, 0)}
ACTION_POS = {("A", "a1"): (1.9, 1.2), ("A", "a2"): (1.9, -1.3)}
ACT_TEX = {"a1": "a_1", "a2": "a_2", "go": "a"}

# --------------------------------------------------------------------------- #
# 2. Backward evaluation (this example is acyclic)                             #
# --------------------------------------------------------------------------- #
chain = BellmanChain(T, PI, TERMINAL, GAMMA)
chain.state_value(FOCUS)
V = chain.values
ACTS = list(PI[FOCUS])
Q = {a: chain.action_values[(FOCUS, a)] for a in ACTS}

# --------------------------------------------------------------------------- #
# 3. Colours                                                                   #
# --------------------------------------------------------------------------- #
C_PI = "#1f77b4"    # policy
C_P = "#e07b00"     # transition probability
C_R = "#2ca02c"     # reward
C_G = "#d62728"     # discount
C_V = "#8e44ad"     # successor value
C_TXT = "#222222"
C_GREY = "#555555"


def m(s, c=C_TXT):
    """Piece rendered with mathtext."""
    return (f"${s}$", c)


def t(s, c=C_GREY):
    """Piece rendered as plain text."""
    return (s, c)


def num(x, nd=2):
    return f"{x:.{nd}f}"


def g(x):
    return f"{x:g}"


def rtxt(r):
    return "r=0" if r == 0 else f"r={r:+g}"


# --------------------------------------------------------------------------- #
# 4. Steps                                                                     #
# --------------------------------------------------------------------------- #
steps = [dict(kind="intro"), dict(kind="goal")]
steps += [dict(kind=kind, s=s) for kind, s in chain.events
          if kind in ("terminal", "state") and s != FOCUS]
steps.append(dict(kind="outer"))
for a in ACTS:
    steps += [dict(kind="subst", a=a), dict(kind="eval", a=a)]
steps += [dict(kind="combine"), dict(kind="result")]


def successors(a):
    return [sp for sp, _, _ in T[(FOCUS, a)]]


def caption(i):
    st = steps[i]
    k = st["kind"]
    a = st.get("a")
    if k == "intro":
        return (f"The MDP. In state {FOCUS} the agent chooses an action following its policy "
                f"\u03c0 (blue arrows). Each action then sends it to a random next state, with a "
                f"probability p and a reward r (orange arrows). Both choices and outcomes are uncertain.")
    if k == "goal":
        return (f"Goal: V\u03c0({FOCUS}) = the expected discounted return when starting in {FOCUS} and "
                f"following \u03c0. The Bellman equation writes it using the values of the successor "
                f"states. We must first compute those values, working backwards from the terminal state.")
    if k == "terminal":
        return f"{st['s']} is terminal: no rewards follow, so V\u03c0({st['s']}) = 0."
    if k == "state":
        s = st["s"]
        return (f"Compute V\u03c0({s}) using its policy, transition rewards and already computed "
                f"successor values. This value can now be used by its predecessors.")
    if k == "outer":
        return ("Outer sum: average over the agent's choices. Every action is weighted by how likely "
                "the policy is to pick it: \u03c0(a|s).")
    if k == "subst":
        return (f"Inner sum for {a}: average over what the environment may do. Each successor s' is "
                f"weighted by P(s'|{FOCUS},{a}) and contributes R + \u03b3\u00b7V(s'). Numbers are read "
                f"directly from the highlighted edges.")
    if k == "eval":
        return (f"Evaluate: this is Q({FOCUS},{a}) = {num(Q[a])}, the expected return of action {a}. "
                f"This is an expectation over the possible transitions.")
    if k == "combine":
        return ("Plug the action values back into the outer sum, weighted by the policy "
                "probabilities.")
    return (f"Result: V\u03c0({FOCUS}) = {num(V[FOCUS], 3)}. It is the mean over every random choice "
            f"and every random transition, which is why we need the expectation.")


def highlight(i):
    """Return (edge_ids or None, node_set or None) to emphasise at step i."""
    st = steps[i]
    k = st["kind"]
    if k in ("intro", "goal"):
        return None, None
    if k == "terminal":
        return set(), {st["s"]}
    if k == "state":
        s = st["s"]
        edges, nodes = set(), {s}
        for a in PI[s]:
            for sp, _, _ in T[(s, a)]:
                nodes.add(sp)
                edges.add(("det", s, sp))
                edges.add(("pi", s, a))
                edges.add(("tr", s, a, sp))
        return edges, nodes
    edges, nodes = set(), {FOCUS}

    def add_action(a):
        edges.add(("pi", FOCUS, a))
        for sp in successors(a):
            edges.add(("tr", FOCUS, a, sp))
            nodes.add(sp)

    if k in ("subst", "eval"):
        add_action(st["a"])
    elif k == "outer" or k == "combine":
        for a in ACTS:
            edges.add(("pi", FOCUS, a))
    else:  # result
        for a in ACTS:
            add_action(a)
    return edges, nodes


# --------------------------------------------------------------------------- #
# 5. Formula pieces                                                            #
# --------------------------------------------------------------------------- #
GENERAL = [
    m(r"V^{\pi}(s)"), m("="), m(r"\sum_{a}"), m(r"\pi(a|s)", C_PI),
    m(r"\sum_{s'}"), m(r"P(s'|s,a)", C_P), m("["), m(r"R(s,a,s')", C_R), m("+"),
    m(r"\gamma", C_G), m(r"V^{\pi}(s')", C_V), m("]"),
]
LEGEND = [
    [m(r"\pi(a|s)", C_PI), t("  policy: how likely the agent picks action a")],
    [m(r"P(s'|s,a)", C_P), t("  transition probability: the environment's randomness")],
    [m(r"R", C_R), t("  immediate reward     "), m(r"\gamma", C_G), t("  discount     "),
     m(r"V^{\pi}(s')", C_V), t("  value of the successor state")],
]


def pieces_V(stage):
    head = [m(rf"V^{{\pi}}({FOCUS})"), m("=")]
    if stage == "unknown":
        return head + [m("?")]
    if stage == "sym":
        out = head
        for j, a in enumerate(ACTS):
            if j:
                out.append(m("+"))
            out += [m(g(PI[FOCUS][a]), C_PI), m(r"\cdot"), m(rf"Q({FOCUS},{ACT_TEX[a]})")]
        return out
    out = head
    for j, a in enumerate(ACTS):
        if j:
            out.append(m("+"))
        out += [m(g(PI[FOCUS][a]), C_PI), m(r"\cdot"), m(num(Q[a]))]
    if stage == "final":
        out.append(m("="))
        for j, a in enumerate(ACTS):
            if j:
                out.append(m("+"))
            out.append(m(num(PI[FOCUS][a] * Q[a], 3)))
        out += [m("="), m(num(V[FOCUS], 3), C_G)]
    return out


def pieces_S(a):
    out = [m(rf"Q({FOCUS},{ACT_TEX[a]})"), m("=")]
    for j, (sp, p, r) in enumerate(T[(FOCUS, a)]):
        if j:
            out.append(m("+"))
        out += [m(g(p), C_P), m(r"\cdot"), m("["), m(g(r), C_R), m("+"), m(g(GAMMA), C_G),
                m(r"\cdot"), m(num(V[sp]), C_V), m("]")]
    return out


def pieces_E(a):
    out = [m("=")]
    for j, (sp, p, r) in enumerate(T[(FOCUS, a)]):
        if j:
            out.append(m("+"))
        out += [m(g(p), C_P), m(r"\cdot"), m(num(r + GAMMA * V[sp]))]
    out += [m("="), m(num(Q[a]), C_TXT)]
    return out


def pieces_chain(s):
    out = [m(rf"V^{{\pi}}({s})"), m("=")]
    for j, (a, policy_prob) in enumerate(PI[s].items()):
        if j:
            out.append(m("+"))
        out += [m(g(policy_prob), C_PI), m(r"\cdot"), m("(")]
        for k, (sp, p, r) in enumerate(T[(s, a)]):
            if k:
                out.append(m("+"))
            out += [m(g(p), C_P), m(r"\cdot"), m("["), m(g(r), C_R), m("+"),
                    m(g(GAMMA), C_G), m(r"\cdot"), m(num(V[sp]), C_V), m("]")]
        out.append(m(")"))
    return out + [m("="), m(num(V[s]), C_V)]


def known_states(i):
    return {st["s"] for st in steps[:i + 1] if st["kind"] in ("terminal", "state")}


ROW_ORDER = ["V"] + [(kind, a) for a in ACTS for kind in ("S", "E")]


def rows_at(i):
    vstage, seenS, seenE = None, [], []
    for st in steps[: i + 1]:
        k = st["kind"]
        if k == "goal":
            vstage = "unknown"
        elif k == "outer":
            vstage = "sym"
        elif k == "subst":
            seenS.append(st["a"])
        elif k == "eval":
            seenE.append(st["a"])
        elif k == "combine":
            vstage = "num"
        elif k == "result":
            vstage = "final"
    cur = steps[i]
    if cur["kind"] in ("goal", "outer", "combine", "result"):
        active = "V"
    elif cur["kind"] == "subst":
        active = ("S", cur["a"])
    elif cur["kind"] == "eval":
        active = ("E", cur["a"])
    else:
        active = None
    rows = {}
    if vstage:
        rows["V"] = pieces_V(vstage)
    for a in seenS:
        rows[("S", a)] = pieces_S(a)
    for a in seenE:
        rows[("E", a)] = pieces_E(a)
    return rows, active


# --------------------------------------------------------------------------- #
# 6. Drawing helpers                                                           #
# --------------------------------------------------------------------------- #
def get_renderer(fig):
    if hasattr(fig, "_get_renderer"):
        return fig._get_renderer()
    return fig.canvas.get_renderer()


def draw_pieces(ax, x, y, pieces, fs=14, gap_px=5):
    """Draw coloured text/mathtext pieces one after the other on a single line."""
    r = get_renderer(ax.figure)
    ax_w = ax.get_window_extent(r).width
    for s, c in pieces:
        tx = ax.text(x, y, s, color=c, fontsize=fs, transform=ax.transAxes,
                     va="center", ha="left")
        bb = tx.get_window_extent(r)
        x += (bb.width + gap_px) / ax_w
    return x


def add_arrow(ax, p0, p1, sa, sb, color, lw, alpha):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=16,
                                 shrinkA=sa, shrinkB=sb, color=color, lw=lw,
                                 alpha=alpha, zorder=2))


def add_label(ax, p0, p1, tpos, lines, alpha):
    x = p0[0] + (p1[0] - p0[0]) * tpos
    y = p0[1] + (p1[1] - p0[1]) * tpos
    n = len(lines)
    for k, (txt, c) in enumerate(lines):
        ax.annotate(txt, (x, y), xytext=(0, (n - 1) * 7 - 14 * k), textcoords="offset points",
                    ha="center", va="center", fontsize=10.5, color=c, alpha=alpha, zorder=5,
                    bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85 * alpha))


def build_edges():
    """List of edge descriptions derived from the MDP tables."""
    edges = []
    for s in STATES:
        if s in TERMINAL:
            continue
        for a in PI[s]:
            outs = T[(s, a)]
            if len(PI[s]) == 1 and len(outs) == 1 and outs[0][1] == 1.0:
                sp, p, r = outs[0]
                edges.append(dict(id=("det", s, sp), kind="det", p0=POS[s], p1=POS[sp],
                                  lab=[(f"p={g(p)}", C_P), (rtxt(r), C_R)]))
            else:
                an = ACTION_POS[(s, a)]
                edges.append(dict(id=("pi", s, a), kind="pi", p0=POS[s], p1=an, act=(an, a),
                                  lab=[(f"\u03c0={g(PI[s][a])}", C_PI)]))
                for sp, p, r in outs:
                    edges.append(dict(id=("tr", s, a, sp), kind="tr", p0=an, p1=POS[sp],
                                      lab=[(f"p={g(p)}", C_P), (rtxt(r), C_R)]))
    return edges


EDGES = build_edges()


def draw_graph(ax, i):
    ax.clear()
    ax.set_xlim(-1, 9)
    ax.set_ylim(-2.5, 2.9)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title("The MDP (policy \u03c0 fixed)", fontsize=14, color=C_TXT)
    hl_edges, hl_nodes = highlight(i)

    for e in EDGES:
        on = hl_edges is None or e["id"] in hl_edges
        alpha, lw = (1.0, 2.6) if (on and hl_edges is not None) else (1.0, 1.8) if on else (0.18, 1.4)
        color = C_PI if e["kind"] == "pi" else C_P
        sa = 27 if e["kind"] in ("pi", "det") else 6
        sb = 6 if e["kind"] == "pi" else 27
        add_arrow(ax, e["p0"], e["p1"], sa, sb, color, lw, alpha)
        tpos = 0.5 if e["kind"] != "tr" else 0.55
        add_label(ax, e["p0"], e["p1"], tpos, e["lab"], alpha)

    # action nodes
    for (s, a), (x, y) in ACTION_POS.items():
        pi_id = ("pi", s, a)
        on = hl_edges is None or pi_id in hl_edges
        ax.plot([x], [y], marker="s", ms=11, color=C_PI, alpha=1.0 if on else 0.25, zorder=4)
        ax.text(x, y + 0.42, a, ha="center", va="center", fontsize=11, color=C_PI,
                alpha=1.0 if on else 0.25)

    # state nodes
    for s, (x, y) in POS.items():
        on = hl_nodes is None or s in hl_nodes
        alpha = 1.0 if on else 0.3
        focus = s == FOCUS and i >= 1
        ax.add_patch(Circle((x, y), 0.5, fc="#fff0b3" if focus else "#eef3fb",
                            ec="#222", lw=3 if focus else 1.5, alpha=alpha, zorder=3))
        if s in TERMINAL:
            ax.add_patch(Circle((x, y), 0.4, fc="none", ec="#222", lw=1.2, alpha=alpha, zorder=3))
        ax.text(x, y, s, ha="center", va="center", fontsize=16, fontweight="bold",
                alpha=alpha, zorder=6)
        if i >= 1:
            if s == FOCUS:
                label = f"V({s}) = {num(V[s], 3)}" if steps[i]["kind"] == "result" else f"V({s}) = ?"
                col = C_G if steps[i]["kind"] == "result" else C_GREY
            elif s in known_states(i):
                label = f"V({s}) = {num(V[s])}"
                col = C_V
            else:
                label, col = f"V({s}) = ?", C_GREY
            ax.text(x, y - 0.85, label, ha="center", va="center", fontsize=11.5,
                    color=col, alpha=alpha, zorder=6)

    # mini legend
    ax.text(-0.9, -2.0, "\u25b6 agent's choice (policy \u03c0)", color=C_PI, fontsize=10.5, va="center")
    ax.text(-0.9, -2.4, "\u25b6 environment's random transition (p, r)", color=C_P, fontsize=10.5,
            va="center")


def draw_panel(ax, i):
    ax.clear()
    ax.axis("off")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)

    ax.text(0.01, 0.975, "Bellman expectation equation", fontsize=15, fontweight="bold",
            color=C_TXT, va="center", transform=ax.transAxes)
    draw_pieces(ax, 0.01, 0.89, GENERAL, fs=16)
    for k, line in enumerate(LEGEND):
        draw_pieces(ax, 0.02, 0.78 - 0.065 * k, line, fs=11.5, gap_px=3)
    ax.plot([0.01, 0.99], [0.60, 0.60], color="#bbb", lw=1, transform=ax.transAxes)

    st = steps[i]
    target = st.get("s", FOCUS)
    ax.text(0.01, 0.555, f"Instance for s = {target}", fontsize=13, fontweight="bold",
            color=C_TXT, va="center", transform=ax.transAxes)

    if i == 0:
        ax.text(0.02, 0.40, "Press  Next \u25b6  to build the formula\nfor this MDP step by step.",
                fontsize=12, color=C_GREY, va="center", transform=ax.transAxes)
        return

    if st["kind"] == "terminal":
        draw_pieces(ax, 0.015, 0.465,
                    [m(rf"V^{{\pi}}({target})"), m("="), m("0", C_V),
                     t("  (terminal: no future rewards)")], fs=14)
        return
    if st["kind"] == "state":
        draw_pieces(ax, 0.015, 0.465, pieces_chain(target), fs=14)
        return

    rows, active = rows_at(i)
    y0, dy = 0.465, 0.085
    for idx, key in enumerate(ROW_ORDER):
        if key not in rows:
            continue
        y = y0 - idx * dy
        if key == active:
            ax.add_patch(Rectangle((0.005, y - 0.037), 0.99, 0.074, fc="#fff6cc", ec="#e6c200",
                                   lw=1, transform=ax.transAxes, zorder=0))
        indent = 0.03 if (isinstance(key, tuple) and key[0] == "E") else 0.015
        draw_pieces(ax, indent, y, rows[key], fs=14)

    known = ", ".join(f"V({s}) = {num(V[s])}" for s in STATES if s in known_states(i))
    ax.text(0.01, 0.035, f"Computed successor values:  {known or 'none yet'}", fontsize=10.5,
            color=C_V, va="center", transform=ax.transAxes)


# --------------------------------------------------------------------------- #
# 7. Figure + interaction                                                      #
# --------------------------------------------------------------------------- #
def build_figure():
    fig = plt.figure(figsize=(15, 8.5))
    fig.canvas.manager.set_window_title("Bellman equation \u2013 state value function") \
        if getattr(fig.canvas, "manager", None) else None
    ax_g = fig.add_axes([0.02, 0.22, 0.50, 0.74])
    ax_p = fig.add_axes([0.54, 0.22, 0.45, 0.74])
    ax_c = fig.add_axes([0.02, 0.09, 0.96, 0.12])
    ax_prev = fig.add_axes([0.36, 0.015, 0.12, 0.06])
    ax_next = fig.add_axes([0.52, 0.015, 0.12, 0.06])
    ax_c.axis("off")

    state = {"i": 0}
    btn_prev = Button(ax_prev, "\u25c0 Previous")
    btn_next = Button(ax_next, "Next \u25b6")
    counter = fig.text(0.50, 0.085, "", ha="center", va="center", fontsize=10, color=C_GREY)

    def render():
        i = state["i"]
        draw_graph(ax_g, i)
        draw_panel(ax_p, i)
        ax_c.clear()
        ax_c.axis("off")
        ax_c.text(0.005, 0.55, caption(i), fontsize=12.5, color=C_TXT, va="center",
                  ha="left", wrap=True, transform=ax_c.transAxes)
        counter.set_text(f"Step {i + 1} / {len(steps)}")
        btn_prev.label.set_color("#aaa" if i == 0 else "black")
        btn_next.label.set_color("#aaa" if i == len(steps) - 1 else "black")
        fig.canvas.draw_idle()

    def go(delta):
        state["i"] = max(0, min(len(steps) - 1, state["i"] + delta))
        render()

    btn_prev.on_clicked(lambda _e: go(-1))
    btn_next.on_clicked(lambda _e: go(+1))

    def on_key(e):
        if e.key in ("right", "n", " "):
            go(+1)
        elif e.key in ("left", "p", "backspace"):
            go(-1)
        elif e.key == "home":
            go(-len(steps))

    fig.canvas.mpl_connect("key_press_event", on_key)
    fig.canvas.mpl_connect("resize_event", lambda _e: render())
    render()
    fig._widgets = (btn_prev, btn_next)       # keep references alive
    return fig, state, render


if __name__ == "__main__":
    print("Exact values from backward evaluation:",
          {s: round(v, 4) for s, v in V.items()})
    build_figure()
    plt.show()