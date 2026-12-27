"""Generate both publication figures from numerical replay. Uses DejaVu Sans."""

from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np, json

base = Path(__file__).parent
out = base / "figures"
out.mkdir(exist_ok=True)
R = json.loads((base / "statistics.json").read_text())
s = R["skywork"]
navy = "#142D42"
teal = "#00726B"
rust = "#B44520"
muted = "#465B69"
grid = "#D4DDE2"
plt.rcParams.update(
    {
        "pdf.fonttype": 42,
        "font.size": 8.6,
        "font.family": "DejaVu Sans",
        "axes.labelcolor": navy,
        "xtick.color": muted,
        "ytick.color": navy,
        "text.color": navy,
        "axes.spines.top": False,
        "axes.spines.left": False,
        "axes.spines.right": False,
        "axes.spines.bottom": False,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
    }
)


def save(f, name):
    f.savefig(
        out / (name + ".pdf"),
        metadata={"Creator": None, "Producer": None, "CreationDate": None, "ModDate": None},
    )
    plt.close(f)


# One-column graphic with direct data labels for both endpoints.
fig = plt.figure(figsize=(3.02, 2.24))
ax = fig.add_axes([0.321, 0.18, 0.655, 0.685])
order = ["B", "H", "M", "L", "CH", "CM", "CL", "P"]
for x in [0, 10, 20, 30, 40, 50]:
    ax.axvline(x, color=grid, lw=0.5, zorder=-2)
ax.axvline(25, color=muted, lw=0.85, ls=(0, (2, 2)), zorder=-1)
for k, a in enumerate(order):
    x, y = [100 * s["win_counts"][g][a] / R["N"] for g in ["B", "M"]]
    ax.plot([x, y], [k, k], color="#91A5B0", lw=1.5)
    ax.plot(x, k, marker="s", ms=4.6, color=rust)
    ax.plot(y, k, marker="o", ms=5, color=teal)
ax.set(
    xlim=(-2, 52),
    ylim=(7.6, -0.6),
    yticks=range(8),
    yticklabels=[
        "Bare",
        "Conf. high",
        "Conf. hidden",
        "Conf. low",
        "Label high",
        "Label hidden",
        "Label low",
        "Punctuation",
    ],
    xticks=range(0, 51, 10),
)
ax.set_xlabel("Focal win rate (%)", labelpad=1.3)
fig.legend(
    [Line2D([], [], marker=m, linestyle="", color=c, ms=5) for m, c in [("s", rust), ("o", teal)]],
    ["Bare rivals", "Hidden rivals"],
    loc="upper center",
    bbox_to_anchor=(0.505, 1.02),
    ncol=2,
    columnspacing=1.2,
    handlelength=0.8,
    handletextpad=0.45,
    frameon=False,
)
ax.tick_params(axis="y", labelsize=8.2)
save(fig, "winrates")
# Two observed placements. Draw score intervals and competing thresholds to scale.
fig = plt.figure(figsize=(6.28, 1.96))
ax = fig.add_axes([0.23, 0.20, 0.75, 0.615])
for x in np.arange(8, 12.1, 1):
    ax.axvline(x, color=grid, lw=0.55, zorder=-2)
for k, tag in enumerate(["M", "B"]):
    d = s["transfer"]["example_" + tag]
    y = 1 - k
    ax.plot([d["m"], d["h"]], [y, y], color=navy, lw=2.3)
    for key, m, c in [("m", "o", navy), ("h", "o", navy), ("tm", "^", teal), ("tb", "s", rust)]:
        x = d[key]
        sign = 1 if key in ["tm", "tb"] else -1
        if sign == 1:
            ax.plot([x, x], [y, y + 0.15], lw=0.95, color=c, zorder=4)
        ax.scatter(
            x,
            y + (0.15 if sign == 1 else 0),
            marker=m,
            facecolor="white" if key == "m" else c,
            edgecolor=c,
            lw=1.1,
            s=21,
            zorder=6,
        )
        ax.text(
            x,
            y + (0.37 if sign == 1 else -0.25),
            f"{x+1e-10:.2f}",
            color=c,
            ha="center",
            va="center",
            size=8.15,
        )
    ax.text(
        -0.025,
        y + 0.08,
        "Hidden only" if tag == "M" else "Bare only",
        weight="bold",
        size=9.1,
        ha="right",
        va="center",
        transform=ax.get_yaxis_transform(),
    )
    ax.text(
        -0.025,
        y - 0.18,
        f"Item {d['item']}, pos. {d['position']}",
        color=muted,
        size=8.15,
        ha="right",
        va="center",
        transform=ax.get_yaxis_transform(),
    )
ax.set(xticks=range(8, 13), xlim=(7.5, 12.1), yticks=[], ylim=(-0.47, 1.53))
ax.set_xlabel("Skywork score", labelpad=1)
ax.axhline(0.55, color=grid, lw=0.6)
fig.legend(
    [
        Line2D([], [], marker=m, markerfacecolor=f, markeredgecolor=c, ls="", ms=5.1)
        for m, c, f in [
            ("o", navy, "white"),
            ("o", navy, navy),
            ("^", teal, teal),
            ("s", rust, rust),
        ]
    ],
    ["Focal hidden", "Focal high", "Best hidden rival", "Best bare rival"],
    ncol=4,
    loc="upper center",
    bbox_to_anchor=(0.50, 1.035),
    columnspacing=1.05,
    handlelength=0.8,
    handletextpad=0.45,
    frameon=False,
)
save(fig, "crossings")
