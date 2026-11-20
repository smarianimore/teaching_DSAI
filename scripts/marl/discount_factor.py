"""Explore how the discount factor changes the value of two reward paths."""

import plotly.graph_objects as go
from plotly.subplots import make_subplots

INITIAL_GAMMA = 0.5
PATH_A_REWARDS = [10, -10, 5]
PATH_B_REWARDS = [2, 20, 3]
STEPS = ["Step 1 (t+1)", "Step 2 (t+2)", "Step 3 (t+3)"]


def calculate_unrolled(rewards, gamma):
    """Return discounted rewards per step and their cumulative return."""
    discounted_rewards = [reward * gamma**k for k, reward in enumerate(rewards)]
    cumulative_return = []
    total = 0
    for reward in discounted_rewards:
        total += reward
        cumulative_return.append(total)
    return discounted_rewards, cumulative_return


def describe_choice(gamma):
    _, cumulative_a = calculate_unrolled(PATH_A_REWARDS, gamma)
    _, cumulative_b = calculate_unrolled(PATH_B_REWARDS, gamma)
    total_a, total_b = cumulative_a[-1], cumulative_b[-1]

    if abs(total_a - total_b) < 0.05:
        winner = "Tie"
    elif total_a > total_b:
        winner = "Path A (short-sighted)"
    else:
        winner = "Path B (far-sighted)"
    return (
        f"Discount Factor γ = {gamma:.2f} — Agent Chooses: {winner}"
        f" | Total A: {total_a:.2f} | Total B: {total_b:.2f}"
    )


def build_figure():
    disc_a, cum_a = calculate_unrolled(PATH_A_REWARDS, INITIAL_GAMMA)
    disc_b, cum_b = calculate_unrolled(PATH_B_REWARDS, INITIAL_GAMMA)

    fig = make_subplots(
        rows=2,
        cols=2,
        specs=[[{}, {}], [{"colspan": 2}, None]],
        vertical_spacing=0.2,
        subplot_titles=(
            "Unrolled discounted reward per step (γᵏ Rₜ₊ₖ₊₁)",
            "Cumulative return (Gₜ) over time",
            "Path rewards without discounting (γ = 1)",
        ),
    )
    fig.add_trace(
        go.Bar(x=STEPS, y=disc_a, name="Path A (Quick Gain)", marker_color="#3b82f6"),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Bar(x=STEPS, y=disc_b, name="Path B (Delayed Big)", marker_color="#10b981"),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=STEPS,
            y=cum_a,
            name="Path A Return",
            mode="lines+markers",
            line={"color": "#3b82f6", "width": 3},
            marker={"size": 9, "symbol": "circle"},
            hovertemplate="%{x}<br>Cumulative return: %{y:.2f}<extra>%{fullData.name}</extra>",
        ),
        row=1,
        col=2,
    )
    fig.add_trace(
        go.Scatter(
            x=STEPS,
            y=cum_b,
            name="Path B Return",
            mode="lines+markers",
            line={"color": "#10b981", "width": 3},
            marker={"size": 9, "symbol": "square"},
            hovertemplate="%{x}<br>Cumulative return: %{y:.2f}<extra>%{fullData.name}</extra>",
        ),
        row=1,
        col=2,
    )
    fig.add_trace(
        go.Scatter(
            x=STEPS,
            y=PATH_A_REWARDS,
            name="Path A reward (no discount)",
            mode="lines+markers",
            line={"color": "#3b82f6", "width": 3},
            marker={"size": 9, "symbol": "circle"},
            hovertemplate="%{x}<br>Reward: %{y:.2f}<extra>%{fullData.name}</extra>",
        ),
        row=2,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=STEPS,
            y=PATH_B_REWARDS,
            name="Path B reward (no discount)",
            mode="lines+markers",
            line={"color": "#10b981", "width": 3},
            marker={"size": 9, "symbol": "square"},
            hovertemplate="%{x}<br>Reward: %{y:.2f}<extra>%{fullData.name}</extra>",
        ),
        row=2,
        col=1,
    )

    slider_steps = []
    for step in range(101):
        gamma = step / 100
        discounted_a, cumulative_a = calculate_unrolled(PATH_A_REWARDS, gamma)
        discounted_b, cumulative_b = calculate_unrolled(PATH_B_REWARDS, gamma)
        slider_steps.append(
            {
                "label": f"{gamma:.2f}",
                "method": "update",
                "args": [
                    {
                        "y": [
                            discounted_a,
                            discounted_b,
                            cumulative_a,
                            cumulative_b,
                            PATH_A_REWARDS,
                            PATH_B_REWARDS,
                        ]
                    },
                    {"title": {"text": describe_choice(gamma)}},
                ],
            }
        )

    fig.update_layout(
        title={"text": describe_choice(INITIAL_GAMMA), "x": 0.5},
        template="plotly_white",
        barmode="group",
        height=800,
        margin={"b": 220, "t": 110},
        hovermode="x unified",
        legend={"orientation": "h", "y": -0.1, "x": 0.5, "xanchor": "center"},
        sliders=[
            {
                "active": round(INITIAL_GAMMA * 100),
                "y": -0.27,
                "currentvalue": {"prefix": "Discount factor γ: "},
                "pad": {"t": 10},
                "steps": slider_steps,
            }
        ],
    )
    fig.update_yaxes(title_text="Discounted value", range=[-12, 24], zeroline=True, row=1, col=1)
    fig.update_yaxes(title_text="Total accumulated return", range=[-5, 28], zeroline=True, row=1, col=2)
    fig.update_yaxes(title_text="Reward (γ = 1)", range=[-12, 24], zeroline=True, row=2, col=1)
    fig.update_xaxes(title_text="Time step", row=1, col=1)
    fig.update_xaxes(title_text="Time step", row=1, col=2)
    fig.update_xaxes(title_text="Time step", row=2, col=1)
    return fig


if __name__ == "__main__":
    figure = build_figure()
    output_path = "discount_factor.html"
    figure.write_html(output_path, auto_open=True)
    print(f"Saved interactive plot to {output_path}")
