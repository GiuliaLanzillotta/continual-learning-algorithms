"""Build the camera-ready regression figures from the saved evaluations."""

import argparse
from fractions import Fraction
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import matplotlib.ticker as ticker
from matplotlib.transforms import Bbox
import numpy as np
import pandas as pd

from environment import ALPHAS
from pareto import nondominated_mask
from run import HORIZON, EVAL_SEEDS


STYLE = {
    "Incremental ridge": ("#D49A28", "*"),
    "BLS": ("#2877DC", "P"),
    "EWC (diag)": ("#E86F51", "v"),
    "EWC (full GGN)": ("#C65B2C", "D"),
    "Replay": ("#2A9D8F", "p"),
    "GPM": ("#815CDE", "^"),
    "Fine-tuning": ("#6B7380", "X"),
}
ALPHA_LABELS = {0.0: "0", 0.5: "1/2", 1.0: "1"}
ALPHA_COLORS = {0.0: "#6B7380", 0.5: "#2A9D8F", 1.0: "#D49A28"}
KEY = ["alpha", "seed", "task"]


def load_trajectories(path):
    rows = pd.read_csv(path, float_precision="round_trip")
    assert np.isfinite(rows[["average_compute", "excess"]]).all().all()
    assert rows.groupby(["alpha", "family", "configuration_id", "seed"])["task"].agg(
        lambda t: set(t) == set(range(1, HORIZON + 1))
    ).all()
    assert not rows.duplicated(KEY + ["family", "configuration_id"]).any()
    return rows


def summarize_trajectories(rows):
    summaries = []
    for key, run in rows.groupby(["alpha", "family", "configuration_id", "seed"]):
        run = run.sort_values("task")
        cost = run["average_compute"].to_numpy()
        fit_window = run["task"] >= 16
        beta = np.polyfit(np.log(run.loc[fit_window, "task"]), np.log(cost[fit_window] / cost[0]), 1)[0]
        summaries.append(dict(zip(("alpha", "family", "configuration_id", "seed"), key),
                              worst_excess=run["excess"].max(), final_compute=cost[-1],
                              scaling_exponent=beta))
    return pd.DataFrame(summaries)


def select_configurations(rows, epsilon):
    eligible = rows.loc[rows["worst_excess"] <= epsilon]
    picked = eligible.sort_values(["final_compute", "worst_excess", "configuration_id"])
    return picked.drop_duplicates("seed").sort_values("seed")


def scaling_points(summaries):
    points = []
    for (alpha, family), rows in summaries.groupby(["alpha", "family"]):
        previous = None
        for epsilon in sorted(rows["worst_excess"].unique()):
            picked = select_configurations(rows, epsilon)
            configurations = tuple(picked["configuration_id"])
            if len(picked) != len(EVAL_SEEDS) or configurations == previous:
                continue
            previous = configurations
            points.append({
                "alpha": alpha, "family": family, "tolerance": epsilon,
                "mean_exponent": picked["scaling_exponent"].mean(),
                "sample_sd": picked["scaling_exponent"].std(ddof=1),
                **{f"config_seed_{seed}": config for seed, config in zip(EVAL_SEEDS, configurations)},
            })
    return pd.DataFrame(points)


def risk_position(risk):
    return np.log10(1 + np.asarray(risk) / 1e-3)


def risk_axis(ax, maximum, ticks, label=None):
    ax.set_xlim(-0.27, risk_position(maximum))
    ax.set_xticks(risk_position(ticks), [
        "0" if x == 0 else "1" if x == 1 else "10" if x == 10
        else rf"$10^{{{int(round(np.log10(x)))}}}$" for x in ticks
    ])
    if label:
        ax.set_xlabel(label, labelpad=1)


def handles(families):
    return [Line2D([], [], linestyle="", color=STYLE[f][0], marker=STYLE[f][1],
                   markersize=7 if f in ("Incremental ridge", "BLS") else 5,
                   markeredgecolor="white", markeredgewidth=0.3, label=f)
            for f in families]


def save(fig, path, stem):
    fig.savefig(path / f"{stem}.pdf")
    plt.close(fig)


def plot_scaling(points, output):
    fig, axs = plt.subplots(1, 3, figsize=(440 / 72, 166 / 72), sharey=True)
    fig.subplots_adjust(left=0.082, right=0.991, top=0.90, bottom=0.238, wspace=0.050)
    risk_max = 13
    beta_max = 2.66
    for j, (alpha, ax) in enumerate(zip(ALPHAS, axs)):
        panel = points.loc[points["alpha"] == alpha]
        ax.set_yscale("asinh", linear_width=0.025)
        ax.set_ylim(-0.014, beta_max)
        ax.set_yticks([0, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 2],
                      ["0", "0.02", "0.05", "0.1", "0.2", "0.5", "1", "2"])
        risk_axis(ax, risk_max, [0, .01, .1, 1, 10])
        ax.set_title(rf"({chr(97 + j)}) $\alpha={ALPHA_LABELS[alpha]}$", pad=2)
        if j:
            ax.tick_params(axis="y", left=False)

        frontier = panel.loc[nondominated_mask(panel["mean_exponent"], panel["tolerance"])]
        frontier = frontier.sort_values(["tolerance", "mean_exponent"])
        starts = list(frontier["tolerance"])
        for point, end in zip(frontier.itertuples(), starts[1:] + [risk_max]):
            x = float(risk_position(point.tolerance))
            beta = max(0, point.mean_exponent)
            width = float(risk_position(end)) - x
            ax.add_patch(Rectangle((x, beta), width, beta_max - beta,
                                   color=STYLE[point.family][0], alpha=0.25,
                                   linewidth=0, zorder=0))
            ax.hlines(beta, x, x + width, color=STYLE[point.family][0],
                      alpha=0.77, linewidth=0.45, zorder=1)

        ax.grid(color="white", linestyle=(0, (1, 2)), linewidth=0.6, zorder=1)
        ax.axhline(1, color="#667180", lw=0.65, ls=(0, (4, 2)), zorder=2)
        for family, items in panel.groupby("family", sort=False):
            color, marker = STYLE[family]
            reference = family in ("Incremental ridge", "BLS")
            ax.errorbar(risk_position(items["tolerance"]), items["mean_exponent"],
                        yerr=items["sample_sd"], color=color, fmt=marker,
                        markersize={"Incremental ridge": 9, "BLS": 7.7}.get(family, 4.6),
                        markeredgecolor="white", markeredgewidth=0.42,
                        elinewidth=0.55, capsize=1.2, zorder=5 if reference else 3)

        if alpha == 0.5:
            ax.text(risk_position(0.0044), 0.074, "complexity frontier",
                    color="#83858B", fontsize=8.1, rotation=90, ha="center", va="center")
        if alpha == 1:
            ax.text(risk_position(12.4), 0.91, "linear complexity", fontsize=8.1,
                    color="#667180", ha="right", va="top")

    axs[0].set_ylabel(r"$\beta_{\epsilon,\mathcal{A}}(o)$", labelpad=2)
    fig.supxlabel("Excess risk tolerance", y=0.104, fontsize=10)
    fig.legend(handles(STYLE), list(STYLE), loc="lower center", ncol=len(STYLE),
               frameon=False, borderaxespad=0, bbox_to_anchor=(0.53, 0.006),
               handletextpad=0.2, columnspacing=0.85, fontsize=7.9)
    save(fig, output, "environment_complexity_cr")


def plot_fixed_tolerance(rows, summaries, output):
    fig, axs = plt.subplots(2, 3, figsize=(458 / 72, 259 / 72), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.093, right=0.956, top=0.925, bottom=0.169,
                        hspace=0.153, wspace=0.074)
    families_drawn = set()
    for i, epsilon in enumerate((0.2, 0.01)):
        for j, alpha in enumerate(ALPHAS):
            ax = axs[i, j]
            for family in STYLE:
                panel = summaries.loc[(summaries["alpha"] == alpha)
                                      & (summaries["family"] == family)]
                selected = select_configurations(panel, epsilon)
                if len(selected) != len(EVAL_SEEDS):
                    continue
                families_drawn.add(family)
                traces = []
                for run in selected.itertuples():
                    trace = rows.loc[(rows["alpha"] == alpha) & (rows["seed"] == run.seed)
                                     & (rows["configuration_id"] == run.configuration_id)]
                    cost = trace.sort_values("task")["average_compute"].to_numpy()
                    traces.append(cost / cost[0])
                traces = np.asarray(traces)
                tasks = np.arange(1, HORIZON + 1)
                mean, sd = traces.mean(axis=0), traces.std(axis=0, ddof=1)
                color, marker = STYLE[family]
                if np.any(sd > 1e-8):
                    ax.fill_between(tasks, np.maximum(mean - sd, 0.6), mean + sd,
                                    color=color, alpha=0.16, linewidth=0)
                    for trace in traces:
                        ax.plot(tasks, trace, lw=0.6, color=color, alpha=0.54)
                ax.plot(tasks, mean, lw=1.55, color=color)
                # Stagger the endpoint symbols so the almost-flat
                # curves at the looser tolerance remain distinguishable.
                mark_task = {"Replay": 30, "EWC (diag)": 42, "EWC (full GGN)": 53}.get(family, 64)
                marker_size = 6.8 if family in ("Incremental ridge", "BLS") else 5.2
                ax.plot(mark_task, mean[mark_task - 1], marker=marker, ms=marker_size,
                        color=color, mec="white", mew=0.35, zorder=5)

            ax.set_xscale("log", base=2)
            ax.set_yscale("log")
            ax.yaxis.set_minor_locator(ticker.NullLocator())
            ax.set_xticks([1, 4, 16, 64], ["1", "4", "16", "64"])
            ax.set_xlim(0.86, 73)
            ax.set_ylim(0.71, 650)
            ax.grid(color="#D9E0EA", linewidth=0.5, zorder=0)
            ax.tick_params(axis="both", which="both", length=2)
            if j:
                ax.tick_params(axis="y", left=False)
            if not i:
                ax.set_title(rf"$\alpha={ALPHA_LABELS[alpha]}$", pad=3)
                ax.tick_params(axis="x", bottom=False)
        threshold = "0.2" if i == 0 else "10^{-2}"
        axs[i, 2].text(1.08, 0.5, rf"$\epsilon={threshold}$",
                       rotation=270, transform=axs[i, 2].transAxes,
                       ha="center", va="center", fontsize=8.6)
    fig.supylabel("Normalized average compute", x=0.013, fontsize=10)
    fig.supxlabel("Tasks", y=0.093, fontsize=10)
    order = ("Incremental ridge", "EWC (diag)", "EWC (full GGN)", "Replay", "BLS",
             "GPM", "Fine-tuning")
    legend = [family for family in order if family in families_drawn]
    fig.legend(handles(legend), legend, loc="lower center", ncol=len(legend),
               frameon=False, bbox_to_anchor=(0.53, 0.01), fontsize=8.0,
               handletextpad=0.16, columnspacing=1.05)
    save(fig, output, "controlled_regression_fixed_tolerance_cr")


def place_labels(ax, entries, locations):
    """Place the hyperparameter labels in nearby open space."""
    ax.figure.canvas.draw()
    renderer = ax.figure.canvas.get_renderer()
    box = ax.bbox.padded(-2)
    points = [Bbox.from_bounds(x - 6, y - 6, 12, 12)
              for x, y in ax.transData.transform(locations)]
    labels = []
    angles = np.arange(16) * np.pi / 8
    directions = tuple(zip(np.cos(angles), np.sin(angles)))
    for x, y, name, color in entries:
        label = ax.annotate(name, (x, y), (0, 0), textcoords="offset points",
                            fontsize=8.1, color=color, va="center", ha="center",
                            arrowprops={"arrowstyle": "-", "color": color,
                                        "lw": 0.45, "shrinkA": 1, "shrinkB": 2.4},
                            zorder=6)
        best = None
        for radius in (8, 13, 20, 27, 35, 44, 55, 70):
            for dx, dy in directions:
                offset = (radius * dx, radius * dy)
                label.set_position(offset)
                label.update_positions(renderer)
                bounds = plt.Text.get_window_extent(label, renderer).padded(1.3)
                if not (box.contains(bounds.x0, bounds.y0) and box.contains(bounds.x1, bounds.y1)):
                    continue
                conflicts = sum(bounds.overlaps(a) for a in points + labels)
                score = 100 * conflicts + radius
                if best is None or score < best[0]:
                    best = (score, offset, bounds, conflicts)
            if best is not None and best[3] == 0:
                break
        if best is None:
            label.remove()
            raise RuntimeError(f"No label position inside the panel for {name}")
        label.set_position(best[1])
        labels.append(best[2])


def plot_absolute(rows, summaries, output):
    fig, axs = plt.subplots(2, 2, figsize=(516 / 72, 438 / 72))
    fig.subplots_adjust(left=0.092, right=0.976, top=0.956, bottom=0.156,
                        hspace=0.340, wspace=0.260)
    ax = axs[0, 0]
    for alpha in ALPHAS:
        ref = rows.loc[(rows["alpha"] == alpha) & (rows["family"] == "Incremental ridge")
                       & (rows["seed"] == EVAL_SEEDS[0])].sort_values("task")
        ax.plot(ref["task"], ref["average_compute"], color=ALPHA_COLORS[alpha],
                lw=1.9, label=rf"$\alpha={ALPHA_LABELS[alpha]}$")
    ax.set_title("(a) Incremental ridge reference", pad=2)
    ax.set_xscale("log", base=2)
    ax.set_xticks([1, 4, 16, 64], ["1", "4", "16", "64"])
    ax.legend(loc="upper left", frameon=False, handlelength=1.6, handletextpad=0.3,
              borderpad=0.25, fontsize=8.2)
    ax.set_xlabel("Tasks", labelpad=1)

    aggregate = summaries.groupby(["alpha", "family", "configuration_id"], as_index=False)[
        ["worst_excess", "final_compute"]
    ].mean()
    aggregate.to_csv(output / "absolute_cost_risk.csv", index=False)

    for j, (alpha, ax) in enumerate(zip(ALPHAS, axs.flat[1:])):
        displayed = aggregate.loc[aggregate["alpha"] == alpha].copy()
        displayed["risk_x"] = risk_position(displayed["worst_excess"])
        ax.set_yscale("log")
        ax.set_ylim(displayed["final_compute"].min() / 1.55, displayed["final_compute"].max() * 2.4)
        risk_axis(ax, max(2.5, 1.45 * displayed["worst_excess"].max()), [0, .01, .1, 1],
                  "Worst excess risk")
        ax.set_title(rf"({chr(j + 98)}) $\alpha={ALPHA_LABELS[alpha]}$", pad=2)
        local_frontier = displayed.loc[nondominated_mask(displayed["final_compute"],
                                                         displayed["worst_excess"])]
        entries = []
        for family, group in displayed.groupby("family", sort=False):
            color, marker = STYLE[family]
            size = {"Incremental ridge": 120, "BLS": 100}.get(family, 48)
            if family == "GPM":
                group = group.assign(
                    energy=group["configuration_id"].str.extract(r"gpm_e(\d+)_", expand=False).astype(int),
                    sampled=group["configuration_id"].str.rsplit("_s", n=1).str[-1].astype(int))
                size = group["sampled"].map({64: 27, 256: 43, 1024: 65})
                for energy, sweep in group.groupby("energy"):
                    sweep = sweep.sort_values("sampled")
                    ax.plot(sweep["risk_x"], sweep["final_compute"], color=color, alpha=0.72, lw=0.65)
                    point = sweep.iloc[-1]
                    entries.append((point["risk_x"], point["final_compute"],
                                    rf"$e={energy}\%$", color))
            ax.scatter(group["risk_x"], group["final_compute"], s=size, marker=marker,
                       color=color, edgecolor="white", linewidth=0.44, zorder=4)
            for point in group.itertuples():
                if family == "Replay":
                    ratio = Fraction(float(point.configuration_id.split("_r")[1])).limit_denominator(1024)
                    label = rf"$\rho={ratio}$"
                elif family.startswith("EWC"):
                    sample_size = point.configuration_id.split("_s")[1].split("_")[0]
                    label = rf"$s={sample_size}$"
                else:
                    continue
                entries.append((point.risk_x, point.final_compute, label, color))
        frontier_sizes = local_frontier["family"].map(
            {"Incremental ridge": 145, "BLS": 145}).fillna(70)
        ax.scatter(local_frontier["risk_x"], local_frontier["final_compute"], s=frontier_sizes,
                   marker="D", facecolor="none", edgecolor="#D49A28",
                   linewidth=0.9, zorder=3)
        place_labels(ax, entries, displayed[["risk_x", "final_compute"]].to_numpy())

    for ax in axs.flat:
        ax.set_yscale("log")
        ax.yaxis.set_minor_formatter(ticker.NullFormatter())
        ax.set_ylabel("Average compute", labelpad=2)
        ax.grid(color="#D9E0EA", linewidth=0.50, zorder=0)
        ax.tick_params(which="both", length=2.5)
    order = ("Incremental ridge", "Fine-tuning", "EWC (diag)", "EWC (full GGN)", "GPM",
             "Replay", "BLS")
    legend_handles = handles(order)
    for handle in legend_handles:
        handle.set_markersize(1.2 * handle.get_markersize())
    frontier_handle = Line2D([], [], linestyle="", marker="D", markerfacecolor="none",
                             markeredgecolor="#D49A28", markersize=5.6, label="On Pareto frontier")
    fig.legend(legend_handles + [frontier_handle], list(order) + ["On Pareto frontier"],
               loc="lower center", bbox_to_anchor=(0.53, 0.019), ncol=4, frameon=False,
               handletextpad=0.26, columnspacing=1.45, fontsize=9.0)
    save(fig, output, "controlled_regression_compute_cr")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path(__file__).with_name("data") / "evaluation.csv.gz")
    parser.add_argument("--out", type=Path, default=Path("build/figures"))
    args = parser.parse_args()

    plt.rcParams.update({
        "font.family": "STIXGeneral", "mathtext.fontset": "stix", "pdf.fonttype": 42,
        "font.size": 9, "axes.labelsize": 9.0, "axes.titlesize": 10,
        "axes.edgecolor": "#748094", "axes.linewidth": 0.6,
        "xtick.labelsize": 8, "ytick.labelsize": 8,
        "xtick.major.pad": 1.7, "ytick.major.pad": 2.2,
        "figure.facecolor": "white", "axes.facecolor": "white",
    })
    args.out.mkdir(parents=True, exist_ok=True)
    rows = load_trajectories(args.data)
    summaries = summarize_trajectories(rows)
    summaries.to_csv(args.out / "configuration_summary.csv", index=False)
    points = scaling_points(summaries)
    points.to_csv(args.out / "scaling_points.csv", index=False)
    plot_scaling(points, args.out)
    plot_fixed_tolerance(rows, summaries, args.out)
    plot_absolute(rows, summaries, args.out)


if __name__ == "__main__":
    main()
