"""Draw docs/figures/*.svg (light and dark) from real package output: python scripts/docs_figures.py

Every model is an actuarialnam.ANAM fitted to the simulated policies of motor_portfolio.py, the same
data as docs/getting-started.md. Dashed lines are the effects the data were simulated from.
"""

from functools import cache
from pathlib import Path

import matplotlib

matplotlib.use("svg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from motor_portfolio import motor_portfolio, true_effects

from actuarialnam import ANAM
from actuarialnam.lattice import project_monotonic_1d

OUT = Path(__file__).resolve().parents[1] / "docs" / "figures"
MAIN_C, INT_C, NEG_C = "#00957f", "#8a4fd3", "#c07a12"
THEMES = {
    "light": dict(ink="#1f2328", ink2="#5f6670", grid="#e3e5e8", base="#9aa1ab", ring="#ffffff", mid="#f0f0ef",
                  ramp=("#7fd0c1", "#00957f", "#00473d")),
    "dark": dict(ink="#e6e8eb", ink2="#a0a6b0", grid="#343a44", base="#8a909a", ring="#1e2129", mid="#343a44",
                 ramp=("#00604f", "#00a88f", "#a5e6da")),
}
FONT = next(f for f in ("Inter", "Helvetica", "DejaVu Sans") if f in {x.name for x in font_manager.fontManager.ttflist})
LABELS = {"ageph": "Policyholder age", "bm": "Bonus-malus level", "power": "Vehicle power (kW)", "fuel": "Fuel"}
DASH = dict(lw=1.5, ls=(0, (4, 3)))

DATA = motor_portfolio(60_000, seed=1)
TRAIN, VAL = DATA[:45_000], DATA[45_000:]
FIT = dict(X_val=VAL, y_val=VAL["nclaims"], random_state=1, verbose=False)
POLICY = pd.DataFrame({"ageph": [22], "bm": [3], "power": [120], "agec": [4], "fuel": ["diesel"],
                       "use": ["private"], "expo": [0.8]})


def setup(th, figsize, mosaic=None, **kw):
    plt.rcParams.update({
        "font.family": FONT, "font.size": 11.5, "mathtext.fontset": "cm", "text.color": th["ink"],
        "axes.labelcolor": th["ink"], "axes.edgecolor": th["ink2"], "xtick.color": th["ink2"],
        "ytick.color": th["ink2"], "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
        "grid.color": th["grid"], "axes.axisbelow": True, "figure.facecolor": "none", "axes.facecolor": "none",
        "legend.frameon": False, "legend.fontsize": 10.5, "axes.titlesize": 11.5, "axes.titlelocation": "left",
        "axes.prop_cycle": plt.cycler(color=[MAIN_C]), "lines.linewidth": 2, "svg.hashsalt": "actuarialnam",
    })
    if mosaic:
        return plt.subplot_mosaic(mosaic, figsize=figsize, layout="constrained", **kw)
    return plt.subplots(figsize=figsize, layout="constrained", **kw)


def note(ax, th, text, xy, xytext, rad=0.2):
    ax.annotate(text, xy=xy, xytext=xytext, color=th["ink2"], fontsize=10.5, ha="center", arrowprops=dict(
        arrowstyle="->", color=th["ink2"], lw=0.8, connectionstyle=f"arc3,rad={rad}", shrinkA=2, shrinkB=3))


@cache
def ranked():
    """The ranking of Getting Started, with the four main effects that matter kept."""
    model = ANAM(exposure="expo", monotone={"bm": "increasing"}, smoothness=1e-4, marginal_clarity=1e-2)
    model.rank_main_effects(TRAIN, TRAIN["nclaims"], **FIT)
    model.rank_interactions(TRAIN, TRAIN["nclaims"], n_main=4, **FIT)
    return model.choose(n_main=4, n_interactions=1)


@cache
def fitted():
    return ranked().fit(TRAIN, TRAIN["nclaims"], **FIT)


@cache
def fit_main(monotone=None, smoothness=0.0, seed=1):
    """A model of the four main effects only, fitted to 10,000 of the training policies."""
    train = TRAIN[:10_000]
    model = ANAM(exposure="expo", features=["ageph", "bm", "power", "fuel"], interactions=[], smoothness=smoothness,
                 monotone={monotone: "increasing"} if monotone else None)
    return model.fit(train, train["nclaims"], batch_size=1000, **{**FIT, "random_state": seed})


def true_main(name, grid):
    """The true main effect of one factor, centred, with the average of its interactions included."""
    def average(values):
        rows = TRAIN.iloc[:2000]
        return np.array([true_effects(rows.assign(**{name: v})).sum(axis=1).mean() for v in values])
    return average(grid) - average(TRAIN[name].iloc[:2000]).mean()


def fig_anatomy(th):
    fig, axs = setup(th, (8, 8), mosaic=[["ageph", "bm", "power"], ["fuel", "int", "int"], ["sum"] * 3],
                     height_ratios=[1, 1.15, 1.35])
    model = fitted()
    parts = model.predict_components(POLICY).iloc[0]
    for name in ("ageph", "bm", "power"):
        ax, (grid, values) = axs[name], model.effect(name)
        ax.plot(grid, values, color=MAIN_C)
        ax.plot(grid, true_main(name, grid), color=th["ink2"], **DASH)
        ax.plot(POLICY[name], parts[name], "o", ms=8, color=th["ink"], mec=th["ring"], mew=1.5, zorder=4)
        ax.set(xlabel=LABELS[name], title=f"$s_{{\\mathrm{{{name}}}}}$", ylim=(-0.5, 1.15))
    levels, values = model.effect("fuel")
    axs["fuel"].bar(levels, values, width=0.45, color=MAIN_C)
    for i, v in enumerate(true_main("fuel", levels)):
        axs["fuel"].plot([i - 0.32, i + 0.32], [v, v], color=th["ink2"], **DASH)
    axs["fuel"].plot(list(levels).index("diesel"), parts["fuel"], "o", ms=8, color=th["ink"], mec=th["ring"], mew=1.5)
    axs["fuel"].axhline(0, color=th["ink2"], lw=0.8)
    axs["fuel"].set(xlabel="Fuel", title=r"$s_{\mathrm{fuel}}$", ylim=(-0.5, 1.15))
    axs["fuel"].grid(axis="x", visible=False)
    a, b, z = model.effect("ageph", "power")
    cmap = LinearSegmentedColormap.from_list("diverging", [NEG_C, th["mid"], INT_C])
    mesh = axs["int"].pcolormesh(a, b, z.T, cmap=cmap, norm=TwoSlopeNorm(0, -1, 1), shading="gouraud", rasterized=True)
    axs["int"].plot(POLICY["ageph"], POLICY["power"], "o", ms=8, color=th["ink"], mec=th["ring"], mew=1.5)
    axs["int"].set(xlabel=LABELS["ageph"], ylabel="Power (kW)", title=r"$h_{\mathrm{ageph},\,\mathrm{power}}$")
    axs["int"].grid(False)
    fig.colorbar(mesh, ax=axs["int"], extend="both").outline.set_visible(False)

    terms = ["bias", *sorted(model.features_, key=["ageph", "bm", "power", "fuel"].index), "ageph_power", "offset"]
    names = [r"Bias $\beta$", "Age 22", "Bonus-malus 3", "Power 120", "Diesel", r"Age 22 $\times$ power 120", "Exposure 0.8"]
    colours = [th["base"], *[MAIN_C] * 4, INT_C, th["base"]]
    ax, left = axs["sum"], 0.0
    for i, (term, colour) in enumerate(zip(terms, colours)):
        ax.barh(i, parts[term], left=left, height=0.5, color=colour)
        left += parts[term]
        ax.plot([left, left], [i - 0.25, i + 1.25], color=th["ink2"], lw=0.8)
        ax.text(0.04, i, f"{parts[term]:+.2f}", va="center", fontsize=10.5, color=th["ink2"])
    assert np.isclose(np.exp(left), model.predict(POLICY)[0])
    ax.barh(len(terms), left, height=0.5, color=th["ink"])
    ax.text(0.04, len(terms), f"{left:+.2f}", va="center", fontsize=10.5, color=th["ink"])
    ax.set(yticks=range(len(terms) + 1), yticklabels=[*names, r"Sum, $\log \mu$"], ylim=(len(terms) + 0.6, -0.6),
           xlim=(-1.7, 0.25), title=f"One policy: the terms add up to $\\log \\mu$, so $\\mu = {np.exp(left):.3f}$ "
           "expected claims")
    ax.grid(axis="y", visible=False)
    fig.legend([plt.Line2D([], [], color=MAIN_C), plt.Line2D([], [], color=th["ink2"], **DASH),
                plt.Line2D([], [], marker="o", ls="", ms=8, color=th["ink"], mec=th["ring"])],
               ["Fitted effect", "True effect", "The policy below"], loc="outside upper center", ncol=3)
    return fig


def fig_monotone(th):
    fig, axs = setup(th, (8, 3.1), ncols=3, width_ratios=[1, 1, 1.35])
    free, mono = fit_main(seed=3), fit_main(monotone="power", seed=3)
    net = mono.module_.main_subnets["power"]
    keypoints = net.calibrators["power"].keypoints.reshape(-1, 1)
    axs[0].plot(mono.scalers_["power"].inverse_transform(keypoints), net.calibrators["power"].keypoint_outputs.detach(),
                "o-", ms=5, color=MAIN_C)
    axs[0].set(xlabel="Vehicle power (kW)", title="Calibrator $c(x)$", yticks=range(0, 10, 3))
    axs[1].plot(net.lattice.lattice_params.detach(), "o-", ms=5, color=MAIN_C)
    axs[1].set(xlabel="Vertex $a$", title=r"Lattice values $\lambda_a$", xticks=range(0, 10, 3))
    grid = free.effect("power")[0]
    axs[2].plot(*free.effect("power"), color=th["base"], label="Subnetwork, no constraint")
    axs[2].plot(*mono.effect("power"), color=MAIN_C, label="Lattice, increasing")
    axs[2].plot(grid, true_main("power", grid), color=th["ink2"], label="True effect", **DASH)
    axs[2].set(xlabel="Vehicle power (kW)", title=r"Effect $s_{\mathrm{power}}$")
    fig.legend(*axs[2].get_legend_handles_labels(), loc="outside lower center", ncol=3)
    return fig


def fig_projection(th):
    fig, ax = setup(th, (8, 2.9))
    before = torch.tensor([0.0, 0.5, 0.3, 0.9, 1.6, 1.0, 1.15, 1.9, 2.2, 2.1])
    after = project_monotonic_1d(before)
    for i, (b, a) in enumerate(zip(before, after)):
        ax.plot([i, i], [b, a], color=th["ink2"], lw=1)
    ax.plot(before, "o", ms=8, mfc=th["ring"], mec=th["ink2"], mew=1.5, ls="none", label="After the gradient step")
    ax.plot(after, "o-", ms=8, color=MAIN_C, mec=th["ring"], mew=1.5, label="After the projection")
    ax.set(xlabel="Vertex $a$", ylabel=r"$\lambda_a$", xticks=range(10))
    ax.legend(loc="upper left")
    return fig


@cache
def smoothness_path(weights=(0.0, 1e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 1e-1)):
    return {w: fit_main(smoothness=w) for w in weights}


def fig_smoothness(th):
    fig, axs = setup(th, (8, 3.3), ncols=2, width_ratios=[1.5, 1])
    path = smoothness_path()
    for w, colour, label in zip((0.0, 1e-3, 1e-1), th["ramp"], ("0", "10^{-3}", "10^{-1}")):
        axs[0].plot(*path[w].effect("ageph"), color=colour, label=rf"$\omega = {label}$")
    grid = path[0.0].effect("ageph")[0]
    axs[0].plot(grid, true_main("ageph", grid), color=th["ink2"], label="True effect", **DASH)
    axs[0].set(xlabel=LABELS["ageph"], title=r"Effect $s_{\mathrm{ageph}}$")
    axs[0].legend(loc="upper right")
    x = np.arange(len(path))
    loss = [min(m.history_["val_loss"]) for m in path.values()]
    axs[1].plot(x, loss, "o-", ms=6, color=MAIN_C)
    axs[1].set(xticks=x, xticklabels=["0"] + [f"{w:.0e}".replace("e-0", "e-") for w in list(path)[1:]],
               xlabel=r"Smoothness weight $\omega$", title="Best validation loss")
    axs[1].tick_params(axis="x", labelrotation=45)
    return fig


def fig_training(th):
    fig, ax = setup(th, (8, 3))
    history = fitted().history_
    val, epochs = np.array(history["val_loss"]), np.arange(1, len(history["val_loss"]) + 1)
    ax.plot(epochs, history["train_loss"], color=th["base"], label="Training (with penalties)")
    ax.plot(epochs, val, color=MAIN_C, label="Validation")
    best = val.argmin()
    ax.plot(epochs[best], val[best], "o", ms=8, color=MAIN_C, mec=th["ring"], mew=1.5)
    lo, hi = ax.get_ylim()
    note(ax, th, f"Best epoch, {epochs[best]}: these\nweights are kept", (epochs[best], val[best]),
         (epochs[best] - 14, lo + 0.72 * (hi - lo)))
    ax.set(xlabel="Epoch", ylabel="Loss", xlim=(1, None))
    ax.legend(loc="upper right")
    return fig


def fig_selection(th):
    fig, axs = setup(th, (8, 3.6), ncols=2, width_ratios=[1.25, 1])
    model = ranked()
    scores = model.main_importance_
    axs[0].bar(scores.index, scores, width=0.5, color=MAIN_C)
    axs[0].plot([0, len(scores) - 1], [scores.iloc[0], scores.iloc[-1]], color=th["ink2"], **DASH)
    axs[0].axvline(2.5, color=th["ink"], lw=1.2)
    axs[0].text(2.6, scores.iloc[0] * 0.97, "Elbow rule\nstops here", fontsize=10.5, color=th["ink2"], va="top")
    axs[0].set(title="Stage 1: average variance of $s_j$")
    axs[0].grid(axis="x", visible=False)
    gains = {rf"{a} $\times$ {b}": model.baseline_val_loss_ - v for (a, b), v in model._interaction_losses_.items()}
    gains = pd.Series(gains).sort_values()
    axs[1].barh(gains.index, gains * 1000, height=0.5, color=INT_C)
    axs[1].axvline(0, color=th["ink2"], lw=0.8)
    axs[1].set(title="Stage 2: improvement in validation loss", xlabel=r"Improvement $\times\, 1000$")
    axs[1].grid(axis="y", visible=False)
    return fig


def package_plot(th, draw):
    setup(th, (1, 1))
    plt.close()
    plt.rcParams["image.cmap"] = "viridis"
    return draw()


def fig_effects(th):
    fig = package_plot(th, lambda: fitted().plot_effects(ncols=3))
    for ax in fig.axes:
        for line in ax.lines[1:] if ax.get_title() != "Effect of fuel" else ax.lines:
            line.set_color(th["ink2"])
        for mesh in ax.collections:
            mesh.set_rasterized(True)
    return fig


def fig_importance(th):
    fig, ax = setup(th, (8, 2.6))
    fitted().plot_importance(ax=ax)
    ax.grid(axis="y", visible=False)
    return fig


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for mode, th in THEMES.items():
        for name in ("anatomy", "monotone", "projection", "smoothness", "training", "selection", "effects", "importance"):
            fig = globals()[f"fig_{name}"](th)
            fig.savefig(OUT / f"{name}-{mode}.svg", bbox_inches="tight", pad_inches=0.05, metadata={"Date": None})
            plt.close(fig)
