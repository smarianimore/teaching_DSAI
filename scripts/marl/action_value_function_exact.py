#!/usr/bin/env python3
"""
Step-by-step visual explanation of the state-ACTION value function
(Bellman expectation equation for Q), on the same MDP used for V.

    Q^pi(s,a) = sum_s' P(s'|s,a) * [ R(s,a,s') + gamma * sum_a' pi(a'|s') * Q^pi(s',a') ]

The example is acyclic, so action values can be computed backwards from the
terminal state. Cyclic MDPs require solving coupled equations or iterative
policy evaluation instead.

What you see
  * left  : the graph of the MDP (states = circles, actions = small squares,
            probabilistic transitions labelled with probability p and reward r)
  * right : the general formula (colour-coded) and, below it, an *instance* of the
            formula that is built up step by step with the real numbers of the MDP
  * bottom: explanation of the current step, "Previous" / "Next" buttons and a button
            to switch which action of state A is being evaluated (a1 <-> a2)
            (keyboard: <- / -> arrows, Home)

Requirements:  pip install matplotlib
Run         :  python scripts/marl/action_value_function_exact.py
"""

import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, Rectangle
from matplotlib.widgets import Button

if __package__:
    from .bellman_chain import BellmanChain
else:
    from bellman_chain import BellmanChain

# --------------------------------------------------------------------------- #
# 1. The MDP (same as the state-value script)                                  #
# --------------------------------------------------------------------------- #
GAMMA = 0.9
STATES = ["A", "B", "C", "G"]
TERMINAL = {"G"}
FOCUS = "A"                       # state whose actions we evaluate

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
ACTION_POS = {("A", "a1"): (1.9, 1.2), ("A", "a2"): (1.9, -1.3),
              ("B", "go"): (6.0, 1.5), ("C", "go"): (6.0, 0.0)}
ACT_TEX = {"a1": "a_1", "a2": "a_2", "go": "a"}

# --------------------------------------------------------------------------- #
# 2. Backward evaluation (this example is acyclic)                             #
# --------------------------------------------------------------------------- #
ACTS = list(PI[FOCUS])

# the action of FOCUS currently being evaluated (switchable with the button)
CFG = {"a": ACTS[0]}


def cur_a():
    return CFG["a"]


def evaluate_chain():
    chain = BellmanChain(T, PI, TERMINAL, GAMMA)
    chain.action_value(FOCUS, cur_a())
    return chain


chain = evaluate_chain()
V, QTAB = chain.values, chain.action_values


def succ():
    return T[(FOCUS, cur_a())]


def q_focus():
    return QTAB[(FOCUS, cur_a())]


def t_val(r, sp):
    """The bracket  R + gamma * V(s')  for one successor."""
    return r + GAMMA * V[sp]


# --------------------------------------------------------------------------- #
# 3. Colours and piece helpers                                                 #
# --------------------------------------------------------------------------- #
C_PI = "#1f77b4"    # policy
C_P = "#e07b00"     # transition probability
C_R = "#2ca02c"     # reward
C_G = "#d62728"     # discount
C_V = "#8e44ad"     # next-step Q value
C_TXT = "#222222"
C_GREY = "#555555"


def m(s, c=C_TXT):
    return (f"${s}$", c)


def t(s, c=C_GREY):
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
def build_steps():
    st = [dict(kind="intro"), dict(kind="goal")]
    for kind, target in chain.events:
        if kind == "terminal":
            st.append(dict(kind="terminal", s=target))
        elif kind == "action" and target != (FOCUS, cur_a()):
            st.append(dict(kind="action", s=target[0], a=target[1]))
    st.append(dict(kind="outer"))
    for sp, _, _ in succ():
        st += [dict(kind="subst", sp=sp), dict(kind="eval", sp=sp)]
    st += [dict(kind="combine"), dict(kind="result")]
    return st


steps = build_steps()


def outcome(sp):
    for s2, p, r in succ():
        if s2 == sp:
            return p, r


def caption(i):
    st = steps[i]
    k, sp, a = st["kind"], st.get("sp"), cur_a()
    if k == "intro":
        return (f"The same MDP. Now we evaluate an action: Q(A,{a}) is the expected return if the agent "
                f"takes {a} in A and only afterwards follows \u03c0. The first action is given, so the "
                f"remaining randomness is where the environment sends us AND which action \u03c0 picks next.")
    if k == "goal":
        return (f"Goal: Q\u03c0(A,{a}). The Bellman equation uses the Q-values of the next state-action "
                f"pairs. We first compute those values, working backwards from the terminal state.")
    if k == "terminal":
        return (f"{st['s']} is terminal: no action or reward follows, so its future contribution is 0.")
    if k == "action":
        s, action = st["s"], st["a"]
        return (f"Compute Q\u03c0({s},{action}) from the transition rewards and the already computed "
                f"successor action values. This value can now be used by its predecessors.")
    if k == "outer":
        return (f"Outer sum: average over the environment's outcomes s'. Unlike V there is no sum over the "
                f"first action (it is given, so \u03c0(A,{a}) does not appear). Each s' is weighted by "
                f"P(s'|A,{a}); t_s' stands for the bracket R + \u03b3\u00b7(...).")
    if k == "subst":
        if sp in TERMINAL:
            return (f"Successor {sp} is terminal: nothing follows, so the future part is 0 and only the "
                    f"reward of the highlighted edge counts.")
        extra = (f" ({sp} has a single action, so \u03c0 = 1 here; with several actions this sum would "
                 f"average over them.)" if len(PI[sp]) == 1 else "")
        return (f"Successor {sp}: reward R from the edge, plus \u03b3 times the expected Q of the next "
                f"action picked by \u03c0 in {sp}: \u03a3 \u03c0(a'|{sp})\u00b7Q({sp},a').{extra}")
    if k == "eval":
        _, r = outcome(sp)
        return (f"Evaluate: t_{sp} = {num(t_val(r, sp))}. The inner sum equals V\u03c0({sp}) = {num(V[sp])} "
                f"(this is how Q and V are linked).")
    if k == "combine":
        return "Plug the bracket values into the outer sum, weighted by the transition probabilities."
    return (f"Result: Q\u03c0(A,{a}) = {num(q_focus(), 3)}. It is a mean over the random transition and the "
            f"random next action. Averaging the Q-values of A with \u03c0 gives V\u03c0(A).")


def highlight(i):
    """Return (edge_ids, state_nodes, action_nodes) to emphasise, or None for 'no dimming'."""
    st = steps[i]
    k, a = st["kind"], cur_a()
    if k in ("intro", "goal"):
        return None
    if k == "terminal":
        return set(), {st["s"]}, set()
    if k == "action":
        s, action = st["s"], st["a"]
        edges = {("pi", s, action)}
        nodes, anodes = {s}, {(s, action)}
        for sp, _, _ in T[(s, action)]:
            edges.add(("tr", s, action, sp))
            nodes.add(sp)
            for next_action in PI.get(sp, {}):
                edges.add(("pi", sp, next_action))
                anodes.add((sp, next_action))
        return edges, nodes, anodes
    edges, nodes, anodes = set(), {FOCUS}, {(FOCUS, a)}
    for sp, _, _ in succ():
        edges.add(("tr", FOCUS, a, sp))
        nodes.add(sp)

    def add_next(sp):
        for a2 in PI.get(sp, {}):
            edges.add(("pi", sp, a2))
            anodes.add((sp, a2))

    if k in ("subst", "eval"):
        sp = st["sp"]
        edges = {("tr", FOCUS, a, sp)}
        nodes = {FOCUS, sp}
        add_next(sp)
    elif k == "result":
        for sp, _, _ in succ():
            add_next(sp)
    return edges, nodes, anodes


# --------------------------------------------------------------------------- #
# 5. Formula pieces                                                            #
# --------------------------------------------------------------------------- #
GENERAL = [
    m(r"Q^{\pi}(s,a)"), m("="), m(r"\sum_{s'}"), m(r"P(s'|s,a)", C_P), m("["),
    m(r"R(s,a,s')", C_R), m("+"), m(r"\gamma", C_G), m(r"\sum_{a'}"),
    m(r"\pi(a'|s')", C_PI), m(r"Q^{\pi}(s',a')", C_V), m("]"),
]
LEGEND = [
    [m(r"P(s'|s,a)", C_P), t("  transition probability: the environment's randomness")],
    [m(r"\pi(a'|s')", C_PI), t("  policy at the next state: how likely the agent picks a'")],
    [m(r"R", C_R), t("  immediate reward     "), m(r"\gamma", C_G), t("  discount     "),
     m(r"Q^{\pi}(s',a')", C_V), t("  value of next state-action")],
    [m(r"\sum_{a'}\pi(a'|s')\,Q^{\pi}(s',a')=V^{\pi}(s')", C_GREY),
     t("  (the link between Q and V)")],
]


def pieces_Q(stage):
    head = [m(rf"Q^{{\pi}}({FOCUS},{ACT_TEX[cur_a()]})"), m("=")]
    if stage == "unknown":
        return head + [m("?")]
    out = head
    for j, (sp, p, r) in enumerate(succ()):
        if j:
            out.append(m("+"))
        out += [m(g(p), C_P), m(r"\cdot"),
                m(f"t_{{{sp}}}") if stage == "sym" else m(num(t_val(r, sp)))]
    if stage == "final":
        out.append(m("="))
        for j, (sp, p, r) in enumerate(succ()):
            if j:
                out.append(m("+"))
            out.append(m(num(p * t_val(r, sp), 3)))
        out += [m("="), m(num(q_focus(), 3), C_G)]
    return out


def pieces_S(sp):
    _, r = outcome(sp)
    head = [m(f"t_{{{sp}}}"), m("="), m(g(r), C_R), m("+"), m(g(GAMMA), C_G), m(r"\cdot")]
    if sp in TERMINAL:
        return head + [m("0", C_V), t("  (terminal)")]
    body = [m("(")]
    for j, a2 in enumerate(PI[sp]):
        if j:
            body.append(m("+"))
        body += [m(g(PI[sp][a2]), C_PI), m(r"\cdot"), m(num(QTAB[(sp, a2)]), C_V)]
    body.append(m(")"))
    return head + body


def pieces_E(sp):
    _, r = outcome(sp)
    return [m("="), m(g(r), C_R), m("+"), m(g(GAMMA), C_G), m(r"\cdot"), m(num(V[sp]), C_V),
            m("="), m(num(t_val(r, sp)))]


def pieces_chain(s, a):
    out = [m(rf"Q^{{\pi}}({s},{ACT_TEX[a]})"), m("=")]
    for j, (sp, p, r) in enumerate(T[(s, a)]):
        if j:
            out.append(m("+"))
        out += [m(g(p), C_P), m(r"\cdot"), m("["), m(g(r), C_R), m("+"),
                m(g(GAMMA), C_G), m(r"\cdot")]
        if sp in TERMINAL:
            out.append(m("0", C_V))
        else:
            out.append(m("("))
            for k, (next_action, policy_prob) in enumerate(PI[sp].items()):
                if k:
                    out.append(m("+"))
                out += [m(g(policy_prob), C_PI), m(r"\cdot"),
                        m(num(QTAB[(sp, next_action)]), C_V)]
            out.append(m(")"))
        out.append(m("]"))
    return out + [m("="), m(num(QTAB[(s, a)]), C_V)]


def known_actions(i):
    return {(st["s"], st["a"]) for st in steps[:i + 1] if st["kind"] == "action"}


def row_order():
    return ["Q"] + [(k, sp) for sp, _, _ in succ() for k in ("S", "E")]


def rows_at(i):
    stage, seenS, seenE = None, [], []
    for st in steps[: i + 1]:
        k = st["kind"]
        if k == "goal":
            stage = "unknown"
        elif k == "outer":
            stage = "sym"
        elif k == "subst":
            seenS.append(st["sp"])
        elif k == "eval":
            seenE.append(st["sp"])
        elif k == "combine":
            stage = "num"
        elif k == "result":
            stage = "final"
    cur = steps[i]
    if cur["kind"] in ("goal", "outer", "combine", "result"):
        active = "Q"
    elif cur["kind"] == "subst":
        active = ("S", cur["sp"])
    elif cur["kind"] == "eval":
        active = ("E", cur["sp"])
    else:
        active = None
    rows = {}
    if stage:
        rows["Q"] = pieces_Q(stage)
    for sp in seenS:
        rows[("S", sp)] = pieces_S(sp)
    for sp in seenE:
        rows[("E", sp)] = pieces_E(sp)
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
    edges = []
    for s in STATES:
        if s in TERMINAL:
            continue
        for a in PI[s]:
            an = ACTION_POS[(s, a)]
            edges.append(dict(id=("pi", s, a), kind="pi", p0=POS[s], p1=an,
                              lab=[(f"\u03c0={g(PI[s][a])}", C_PI)]))
            for sp, p, r in T[(s, a)]:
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
    hl = highlight(i)
    hl_edges, hl_nodes, hl_anodes = hl if hl else (None, None, None)
    st = steps[i]
    a = cur_a()

    for e in EDGES:
        on = hl_edges is None or e["id"] in hl_edges
        alpha, lw = (1.0, 2.6) if (on and hl_edges is not None) else (1.0, 1.8) if on else (0.18, 1.4)
        color = C_PI if e["kind"] == "pi" else C_P
        sa = 27 if e["kind"] == "pi" else 6
        sb = 6 if e["kind"] == "pi" else 27
        add_arrow(ax, e["p0"], e["p1"], sa, sb, color, lw, alpha)
        add_label(ax, e["p0"], e["p1"], 0.5 if e["kind"] == "pi" else 0.55, e["lab"], alpha)

    # action nodes (+ their Q values)
    for (s, a2), (x, y) in ACTION_POS.items():
        on = hl_anodes is None or (s, a2) in hl_anodes
        al = 1.0 if on else 0.25
        is_focus = (s, a2) == (FOCUS, a) and i >= 1
        ax.plot([x], [y], marker="s", ms=13 if is_focus else 11, color=C_PI, alpha=al, zorder=4,
                mec="#222" if is_focus else C_PI, mew=2 if is_focus else 1)
        ax.text(x, y + 0.42, a2, ha="center", va="center", fontsize=11, color=C_PI, alpha=al)
        if i >= 1:
            if (s, a2) == (FOCUS, a):
                done = st["kind"] == "result"
                lab = f"Q = {num(QTAB[(s, a2)], 3)}" if done else "Q = ?"
                ax.text(x, y - 0.45, lab, ha="center", va="center", fontsize=11.5,
                        color=C_G if done else C_GREY, alpha=al)
            elif s != FOCUS:
                known = (s, a2) in known_actions(i)
                lab = f"Q = {num(QTAB[(s, a2)])}" if known else "Q = ?"
                ax.text(x, y - 0.45, lab, ha="center", va="center",
                        fontsize=11.5, color=C_V if known else C_GREY, alpha=al)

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

    ax.text(-0.9, -2.0, "\u25b6 agent's choice (policy \u03c0)", color=C_PI, fontsize=10.5, va="center")
    ax.text(-0.9, -2.4, "\u25b6 environment's random transition (p, r)", color=C_P, fontsize=10.5,
            va="center")


def draw_panel(ax, i):
    ax.clear()
    ax.axis("off")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)

    ax.text(0.01, 0.975, "Bellman expectation equation for Q", fontsize=15, fontweight="bold",
            color=C_TXT, va="center", transform=ax.transAxes)
    draw_pieces(ax, 0.01, 0.89, GENERAL, fs=15)
    for k, line in enumerate(LEGEND):
        draw_pieces(ax, 0.02, 0.79 - 0.055 * k, line, fs=11, gap_px=3)
    ax.plot([0.01, 0.99], [0.585, 0.585], color="#bbb", lw=1, transform=ax.transAxes)

    st = steps[i]
    target = (st["s"], st["a"]) if st["kind"] == "action" else (FOCUS, cur_a())
    title = (f"Terminal state {st['s']}" if st["kind"] == "terminal"
             else f"Instance for (s, a) = ({target[0]}, {target[1]})")
    ax.text(0.01, 0.55, title, fontsize=13,
            fontweight="bold", color=C_TXT, va="center", transform=ax.transAxes)

    if i == 0:
        ax.text(0.02, 0.40, "Press  Next \u25b6  to build the formula\nfor this MDP step by step.",
                fontsize=12, color=C_GREY, va="center", transform=ax.transAxes)
        return

    if st["kind"] == "terminal":
        draw_pieces(ax, 0.015, 0.46, [m(r"\mathrm{future\ return}"), m("="), m("0", C_V),
                                     t("  (terminal)")], fs=14)
        return
    if st["kind"] == "action":
        draw_pieces(ax, 0.015, 0.46, pieces_chain(*target), fs=14)
        return

    rows, active = rows_at(i)
    order = row_order()
    y0, dy = 0.46, 0.085
    for idx, key in enumerate(order):
        if key not in rows:
            continue
        y = y0 - idx * dy
        if key == active:
            ax.add_patch(Rectangle((0.005, y - 0.037), 0.99, 0.074, fc="#fff6cc", ec="#e6c200",
                                   lw=1, transform=ax.transAxes, zorder=0))
        indent = 0.03 if (isinstance(key, tuple) and key[0] == "E") else 0.015
        draw_pieces(ax, indent, y, rows[key], fs=14)

    known = ", ".join(f"Q({s},{a2}) = {num(QTAB[(s, a2)])}"
                      for (s, a2) in T if (s, a2) in known_actions(i))
    ax.text(0.01, 0.035, f"Computed successor values:  {known or 'none yet'}", fontsize=10.5,
            color=C_V, va="center", transform=ax.transAxes)


# --------------------------------------------------------------------------- #
# 7. Figure + interaction                                                      #
# --------------------------------------------------------------------------- #
def build_figure():
    global steps
    fig = plt.figure(figsize=(15, 8.5))
    if getattr(fig.canvas, "manager", None):
        fig.canvas.manager.set_window_title("Bellman equation \u2013 state-action value function")
    ax_g = fig.add_axes([0.02, 0.22, 0.50, 0.74])
    ax_p = fig.add_axes([0.54, 0.22, 0.45, 0.74])
    ax_c = fig.add_axes([0.02, 0.09, 0.96, 0.12])
    ax_tog = fig.add_axes([0.06, 0.015, 0.22, 0.06])
    ax_prev = fig.add_axes([0.36, 0.015, 0.12, 0.06])
    ax_next = fig.add_axes([0.52, 0.015, 0.12, 0.06])
    ax_c.axis("off")

    state = {"i": 0}
    btn_prev = Button(ax_prev, "\u25c0 Previous")
    btn_next = Button(ax_next, "Next \u25b6")
    btn_tog = Button(ax_tog, "")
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
        btn_tog.label.set_text(f"Evaluate: ({FOCUS}, {cur_a()})  \u21c4 switch")
        fig.canvas.draw_idle()

    def go(delta):
        state["i"] = max(0, min(len(steps) - 1, state["i"] + delta))
        render()

    def switch(_e):
        global chain, V, QTAB, steps
        k = (ACTS.index(cur_a()) + 1) % len(ACTS)
        CFG["a"] = ACTS[k]
        chain = evaluate_chain()
        V, QTAB = chain.values, chain.action_values
        steps = build_steps()
        state["i"] = 0
        render()

    btn_prev.on_clicked(lambda _e: go(-1))
    btn_next.on_clicked(lambda _e: go(+1))
    btn_tog.on_clicked(switch)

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
    fig._widgets = (btn_prev, btn_next, btn_tog)   # keep references alive
    return fig, state, render, switch


if __name__ == "__main__":
    print("Exact values from backward evaluation of the selected action:")
    print("  V:", {s: round(v, 4) for s, v in V.items()})
    print("  Q:", {k: round(v, 4) for k, v in QTAB.items()})
    build_figure()
    plt.show()