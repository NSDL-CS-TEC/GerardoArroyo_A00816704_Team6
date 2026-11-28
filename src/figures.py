import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from matplotlib.ticker import MaxNLocator


INK = "#192b39"
MUTED = "#466176"
TEAL = "#007d79"
RUST = "#a74927"


def save_figure(figure, path, title):
    figure.savefig(
        path, metadata={"Title": title, "Creator": None, "Producer": None, "CreationDate": None},
    )
    plt.close(figure)


def draw_pipeline(path, config):
    simulation = config["simulation"]
    split = config["partition"]
    history = simulation["history_length"]
    figure, axis = plt.subplots(figsize=(8.2, 2.25), layout="constrained")
    axis.set(xlim=(0, 1), ylim=(0, 1))
    axis.set_axis_off()
    stages = (
        ("Simulate", f'{simulation["sessions"]} link sessions',
         f'{simulation["blocks_per_session"]} blocks per session'),
        ("Split sessions",
         f'{split["train_sessions"]} train, {split["validation_sessions"]} validation',
         f'{split["test_sessions"]} test sessions'),
        ("Build histories", f"{history} past rates per target", "Training-only scaling"),
        ("Fit and score", "Ridge and two MLPs", "Session-level test errors"),
    )
    width = 0.208
    positions = (0.012, 0.268, 0.524, 0.780)
    for left, (heading, line_one, line_two) in zip(positions, stages):
        axis.add_patch(FancyBboxPatch(
            (left, 0.25), width, 0.51, boxstyle="round,pad=0.006,rounding_size=0.02",
            fc="#eff6f6", ec="#91aeb0", lw=0.9,
        ))
        center = left + width / 2
        axis.text(center, 0.643, heading, ha="center", va="center",
                  fontsize=13, fontweight="bold", color=INK)
        axis.text(center, 0.487, line_one, ha="center", va="center", fontsize=9.6, color=MUTED)
        axis.text(center, 0.366, line_two, ha="center", va="center", fontsize=9.6, color=MUTED)
    for left, right in zip(positions[:-1], positions[1:]):
        axis.annotate("", xy=(right - 0.008, 0.505), xytext=(left + width + 0.008, 0.505),
                      arrowprops={"arrowstyle": "-|>", "color": TEAL, "lw": 1.3})
    save_figure(figure, path, "Session-level forecasting and evaluation pipeline")


def draw_trace(path, blocks, observed, ridge, chronological, transition, seed):
    figure, axis = plt.subplots(figsize=(7.2, 3.6), layout="constrained")
    axis.plot(blocks, observed, "o-", color=INK, ms=3.2, lw=1.15, label="Observed")
    axis.plot(blocks, ridge, color=RUST, ls="--", lw=1.55, label="Ridge")
    axis.plot(blocks, chronological, color=TEAL, lw=1.75, label=f"Chronological MLP (seed {seed})")
    axis.axvline(transition, color="#657a8a", ls=":", lw=1.5, label="Selected transition")
    axis.set(xlabel="Target block index", ylabel="QBER (%)", ylim=(0, None))
    axis.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=8))
    axis.grid(axis="y", color="#dbe4e9", lw=0.75)
    axis.set_axisbelow(True)
    axis.spines[["top", "right"]].set_visible(False)
    axis.spines[["bottom", "left"]].set_color("#8da1aa")
    axis.tick_params(color="#8da1aa", labelcolor=INK, labelsize=10)
    axis.xaxis.label.set_color(INK)
    axis.yaxis.label.set_color(INK)
    axis.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, frameon=False,
                fontsize=10, labelcolor=INK)
    save_figure(figure, path, "Held-out forecast trace at the first eligible state transition")
