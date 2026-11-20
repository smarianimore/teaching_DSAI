import matplotlib.patches as patches
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider
import numpy as np

# --- Configuration ---
INITIAL_GAMMA = 0.7

# Path A: Deterministic (100% chance of staying on track)
# (probability of reaching step, reward received at step)
PATH_A = [
    (1.0, 10),   # Step 1: 100% chance of +10
    (1.0, -5),   # Step 2: 100% chance of -5
    (1.0, 4),    # Step 3: 100% chance of +4
]

# Path B: Stochastic (80% chance to advance at Step 2, 70% at Step 3; otherwise fails with 0 reward)
PATH_B = [
    (1.0, 2),    # Step 1: 100% chance of +2
    (0.8, 20),   # Step 2: 80% chance of +20 (20% chance of failing -> 0)
    (0.56, 15),  # Step 3: 0.8 * 0.7 = 56% cumulative chance of reaching +15
]

STEPS = ["Step 1\n(t+1)", "Step 2\n(t+2)", "Step 3\n(t+3)"]


def calculate_expected_unrolled(path, gamma):
    """Returns expected discounted rewards per step and cumulative expected return."""
    expected_disc_rewards = []
    for k, (prob, reward) in enumerate(path):
        # Expected discounted reward = P(reach step k) * (gamma^k) * R_k
        val = prob * (gamma ** k) * reward
        expected_disc_rewards.append(val)
    expected_disc_rewards = np.array(expected_disc_rewards)
    cumulative_expected = np.cumsum(expected_disc_rewards)
    return expected_disc_rewards, cumulative_expected


def draw_mdp_diagram(ax):
    """Draws the reference state-transition graph for Path A and Path B."""
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 4.2)
    ax.axis("off")
    ax.set_title("Reference MDP Transition Graph (Probabilities & Raw Rewards)", fontweight="bold", pad=8)

    def draw_node(x, y, label, color="#e2e8f0", edge="#475569"):
        circle = patches.Circle((x, y), 0.35, facecolor=color, edgecolor=edge, linewidth=2, zorder=4)
        ax.add_patch(circle)
        ax.text(x, y, label, ha="center", va="center", fontweight="bold", fontsize=9, zorder=5)

    def draw_arrow(x1, y1, x2, y2, text, color="#334155", rad=0.0, text_offset=(0, 0.18)):
        ax.annotate(
            "", xy=(x2, y2), xytext=(x1, y1),
            arrowprops=dict(arrowstyle="->", color=color, lw=1.8, shrinkA=16, shrinkB=16,
                            connectionstyle=f"arc3,rad={rad}"),
            zorder=2
        )
        mx, my = (x1 + x2) / 2 + text_offset[0], (y1 + y2) / 2 + text_offset[1]
        ax.text(mx, my, text, ha="center", va="center", fontsize=8.5, fontweight="bold",
                color=color, bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="none", alpha=0.85))

    # Start Node
    draw_node(0.8, 2.2, "S0", color="#fef08a", edge="#ca8a04")

    # Path A Nodes (Top)
    draw_node(3.2, 3.4, "A1", color="#dbeafe", edge="#2563eb")
    draw_node(6.0, 3.4, "A2", color="#dbeafe", edge="#2563eb")
    draw_node(8.8, 3.4, "End", color="#cbd5e1", edge="#475569")

    draw_arrow(0.8, 2.2, 3.2, 3.4, "p=1.0 | R=+10", color="#2563eb", rad=-0.12, text_offset=(-0.2, 0.25))
    draw_arrow(3.2, 3.4, 6.0, 3.4, "p=1.0 | R=-5", color="#2563eb", text_offset=(0, 0.25))
    draw_arrow(6.0, 3.4, 8.8, 3.4, "p=1.0 | R=+4", color="#2563eb", text_offset=(0, 0.25))

    # Path B Nodes (Bottom)
    draw_node(3.2, 1.2, "B1", color="#d1fae5", edge="#059669")
    draw_node(6.0, 1.2, "B2", color="#d1fae5", edge="#059669")
    draw_node(8.8, 1.2, "End", color="#cbd5e1", edge="#475569")
    draw_node(6.0, 0.25, "Fail\n(0)", color="#fee2e2", edge="#dc2626")

    draw_arrow(0.8, 2.2, 3.2, 1.2, "p=1.0 | R=+2", color="#059669", rad=0.12, text_offset=(-0.2, -0.28))
    draw_arrow(3.2, 1.2, 6.0, 1.2, "p=0.8 | R=+20", color="#059669", text_offset=(0, 0.25))
    draw_arrow(6.0, 1.2, 8.8, 1.2, "p=0.7 | R=+15", color="#059669", text_offset=(0, 0.25))

    # Failure transitions for Path B
    draw_arrow(3.2, 1.2, 6.0, 0.25, "p=0.2 | R=0", color="#dc2626", rad=0.15, text_offset=(-0.35, -0.2))
    draw_arrow(6.0, 1.2, 6.0, 0.25, "p=0.3 | R=0", color="#dc2626", text_offset=(0.65, 0.0))


# --- Set up Layout (Top: MDP Graph, Bottom: 2 Charts, Very Bottom: Slider) ---
fig = plt.figure(figsize=(12, 8.5))
gs = fig.add_gridspec(2, 2, height_ratios=[1.15, 1.3], hspace=0.35, wspace=0.25, bottom=0.14, top=0.90)

ax_graph = fig.add_subplot(gs[0, :])
ax1 = fig.add_subplot(gs[1, 0])
ax2 = fig.add_subplot(gs[1, 1])

# Draw static MDP graph
draw_mdp_diagram(ax_graph)

x = np.arange(len(STEPS))
width = 0.35

disc_a, cum_a = calculate_expected_unrolled(PATH_A, INITIAL_GAMMA)
disc_b, cum_b = calculate_expected_unrolled(PATH_B, INITIAL_GAMMA)

# Bottom-Left: Unrolled Expected Discounted Reward per Step
bars_a = ax1.bar(x - width/2, disc_a, width, label="Path A (Safe / Immediate)", color="#3b82f6")
bars_b = ax1.bar(x + width/2, disc_b, width, label="Path B (Risky / Delayed)", color="#10b981")

ax1.axhline(0, color="black", linewidth=0.8)
ax1.set_title("Unrolled Expected Step Value: $P(s_k) \\cdot \\gamma^k R_k$", fontweight="bold")
ax1.set_xticks(x)
ax1.set_xticklabels(STEPS)
ax1.set_ylabel("Expected Discounted Reward")
ax1.set_ylim(-7, 18)
ax1.grid(axis="y", linestyle="--", alpha=0.5)
ax1.legend()

# Bottom-Right: Cumulative Expected Return
line_a, = ax2.plot(x, cum_a, marker="o", linewidth=2.5, markersize=8, label="E[G_t] Path A", color="#3b82f6")
line_b, = ax2.plot(x, cum_b, marker="s", linewidth=2.5, markersize=8, label="E[G_t] Path B", color="#10b981")

ax2.axhline(0, color="black", linewidth=0.8)
ax2.set_title("Cumulative Expected Return $\\mathbb{E}[G_t]$", fontweight="bold")
ax2.set_xticks(x)
ax2.set_xticklabels(STEPS)
ax2.set_ylabel("Expected Total Return")
ax2.set_ylim(0, 28)
ax2.grid(True, linestyle="--", alpha=0.5)
ax2.legend()

main_title = fig.suptitle("", fontsize=14, fontweight="bold")
text_a = ax2.text(x[-1], cum_a[-1], "", va="bottom", ha="right", fontweight="bold", color="#1d4ed8")
text_b = ax2.text(x[-1], cum_b[-1], "", va="bottom", ha="right", fontweight="bold", color="#047857")


def update_plot(gamma):
    d_a, c_a = calculate_expected_unrolled(PATH_A, gamma)
    d_b, c_b = calculate_expected_unrolled(PATH_B, gamma)

    for bar, h in zip(bars_a, d_a):
        bar.set_height(h)
    for bar, h in zip(bars_b, d_b):
        bar.set_height(h)

    line_a.set_ydata(c_a)
    line_b.set_ydata(c_b)

    text_a.set_position((x[-1], c_a[-1] + 0.7))
    text_a.set_text(f"E[G_A]: {c_a[-1]:.2f}")

    text_b.set_position((x[-1], c_b[-1] + 0.7))
    text_b.set_text(f"E[G_B]: {c_b[-1]:.2f}")

    winner = "Path A (Safe & Immediate)" if c_a[-1] > c_b[-1] else "Path B (Risky & Delayed)"
    if np.isclose(c_a[-1], c_b[-1], atol=0.05):
        winner = "Tie!"

    main_title.set_text(f"Stochastic RL Return | γ = {gamma:.2f}  →  Optimal Policy: {winner}")
    fig.canvas.draw_idle()


# Interactive Gamma Slider
ax_slider = plt.axes([0.2, 0.04, 0.6, 0.03])
gamma_slider = Slider(
    ax=ax_slider,
    label="Discount Factor (γ) ",
    valmin=0.0,
    valmax=1.0,
    valinit=INITIAL_GAMMA,
    valstep=0.01
)
gamma_slider.on_changed(update_plot)

update_plot(INITIAL_GAMMA)
plt.show()
