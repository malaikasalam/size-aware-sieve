"""
Publication-style figures for the report.

Reads the CSVs written by run_experiments.py, sensitivity_analysis.py,
complexity_analysis.py and competitive_analysis.py, and writes PNGs to
benchmarks/plots/.

Design rules applied everywhere:
  * one consistent colour + marker + line style per algorithm (src/policies.py)
  * one y-axis per chart (no dual axes); related measures go side by side
  * offline bound drawn as a neutral grey line with the unreachable region shaded
  * error bands = +/- 1 standard deviation across seeds
  * recessive grid, no top/right spines, text in neutral inks, never series colour
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.policies import ONLINE_ORDER, STYLES, OFFLINE_LABEL

BENCH = Path("benchmarks")
OUT = BENCH / "plots"

TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e6e6e6"
BOUND_FILL = "#efefef"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.edgecolor": "#bdbdbd",
    "axes.labelcolor": TEXT,
    "axes.titlecolor": TEXT,
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
    "axes.titlelocation": "left",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": GRID,
    "grid.linewidth": 0.8,
    "xtick.color": TEXT_2,
    "ytick.color": TEXT_2,
    "legend.frameon": False,
    "legend.fontsize": 9,
    "figure.dpi": 110,
    "savefig.dpi": 200,
    "savefig.bbox": "tight",
})


def _style(algo: str, highlight: bool = True):
    st = STYLES.get(algo, {})
    lw = 2.6 if (highlight and algo == "Size-Aware SIEVE") else 1.8
    return dict(color=st.get("color", "#555555"), marker=st.get("marker", "o"),
                linestyle=st.get("linestyle", "-"), linewidth=lw, markersize=6,
                markeredgecolor="white", markeredgewidth=0.8)


def _slug(name: str) -> str:
    return "".join(c if c.isalnum() else "_" for c in name.lower()).strip("_").replace("__", "_")


def _pct_axis(ax, which="y"):
    fmt = matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:.0f}%" if abs(v - round(v)) < 1e-6 else f"{v:.1f}%")
    (ax.yaxis if which == "y" else ax.xaxis).set_major_formatter(fmt)


def _cap_axis(ax):
    ax.set_xscale("log")
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v * 100:g}%"))
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xlabel("Cache size (% of trace footprint, log scale)")


# ---------------------------------------------------------------------------
# 1. Miss-ratio curves
# ---------------------------------------------------------------------------
def plot_miss_ratio_curves(summary: pd.DataFrame) -> None:
    for wl, g in summary.groupby("workload"):
        fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
        for ax, metric, bound_col, title in (
            (axes[0], "omr", "bound_omr", "Object miss ratio (lower is better)"),
            (axes[1], "bmr", "bound_bmr", "Byte miss ratio (lower is better)"),
        ):
            b = g[g.algorithm == "LRU"].sort_values("capacity_fraction")
            x = b.capacity_fraction.values
            bound = b[bound_col].values * 100
            ax.fill_between(x, 0, bound, color=BOUND_FILL, zorder=0, linewidth=0)
            ax.plot(x, bound, color=STYLES[OFFLINE_LABEL]["color"], linewidth=1.6,
                    marker="x", label=OFFLINE_LABEL + " (best offline)", zorder=2)
            for algo in ONLINE_ORDER:
                s = g[g.algorithm == algo].sort_values("capacity_fraction")
                if s.empty:
                    continue
                m = s[f"{metric}_mean"].values * 100
                sd = s[f"{metric}_std"].values * 100
                ax.fill_between(s.capacity_fraction, m - sd, m + sd,
                                color=STYLES[algo]["color"], alpha=0.12, linewidth=0, zorder=1)
                ax.plot(s.capacity_fraction, m, label=algo, zorder=3, **_style(algo))
            ax.text(x[0], bound[0] * 0.5 if bound[0] > 8 else bound[0] + 1,
                    " unreachable\n (below offline bound)", fontsize=8, color=TEXT_2, va="center")
            ax.set_title(title)
            ax.set_ylabel("Miss ratio")
            _pct_axis(ax)
            _cap_axis(ax)
            ax.set_ylim(bottom=0)
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="lower center", ncol=7, bbox_to_anchor=(0.5, -0.07))
        runs = int(g.runs.max())
        fig.suptitle(f"{wl}   ·   mean of {runs} run{'s' if runs > 1 else ''}"
                     f"{', band = ±1 std' if runs > 1 else ''}",
                     x=0.01, ha="left", fontsize=12.5, fontweight="bold", color=TEXT)
        fig.tight_layout()
        fig.savefig(OUT / f"mrc_{_slug(wl)}.png")
        plt.close(fig)


# ---------------------------------------------------------------------------
# 2. OMR vs BMR trade-off at one capacity
# ---------------------------------------------------------------------------
def plot_tradeoff(summary: pd.DataFrame, frac: float = 0.05) -> None:
    wls = list(summary.workload.unique())
    cols = 4 if len(wls) > 6 else 3
    rows = int(np.ceil(len(wls) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4.5 * cols, 4.3 * rows))
    axes = np.atleast_1d(axes).ravel()
    for ax, wl in zip(axes, wls):
        g = summary[(summary.workload == wl)]
        avail = sorted(g.capacity_fraction.unique(), key=lambda f: abs(f - frac))
        g = g[g.capacity_fraction == avail[0]]
        lru = g[g.algorithm == "LRU"].iloc[0]
        ax.scatter(lru.bound_bmr * 100, lru.bound_omr * 100, marker="*", s=180,
                   color=STYLES[OFFLINE_LABEL]["color"], zorder=4)
        ax.annotate(OFFLINE_LABEL, (lru.bound_bmr * 100, lru.bound_omr * 100),
                    xytext=(-4, -14), textcoords="offset points", fontsize=8, color=TEXT_2, ha="left")
        pts = []
        for algo in ONLINE_ORDER:
            r = g[g.algorithm == algo]
            if r.empty:
                continue
            r = r.iloc[0]
            st = STYLES[algo]
            x, y = r.bmr_mean * 100, r.omr_mean * 100
            ax.scatter(x, y, s=70, marker=st["marker"], color=st["color"],
                       edgecolor="white", linewidth=1.2, zorder=5)
            pts.append((x, y, algo))
        # Merge labels of points that coincide (e.g. SA-SIEVE identical to SIEVE).
        xr = max(p[0] for p in pts) - min(p[0] for p in pts) + 1e-9
        yr = max(p[1] for p in pts) - min(p[1] for p in pts) + 1e-9
        clusters = []
        for x, y, algo in pts:
            for c in clusters:
                if abs(c[0] - x) < 0.04 * xr and abs(c[1] - y) < 0.04 * yr:
                    c[2].append(algo)
                    break
            else:
                clusters.append([x, y, [algo]])
        short = {"Size-Aware SIEVE": "SA-SIEVE", "Adaptive SA-SIEVE": "Adaptive SA-SIEVE",
                 "GreedyDual-Size": "GDS"}
        placed = []
        for x, y, names in sorted(clusters, key=lambda c: -c[1]):
            text = names[0] if len(names) == 1 else " = ".join(short.get(n, n) for n in names)
            dy = 5
            for px, py, pdy in placed:  # collision avoidance between labels
                if abs(px - x) < 0.45 * xr and abs(py - y) < 0.16 * yr:
                    dy = min(dy, pdy - 16)
            placed.append((x, y, dy))
            ax.annotate(text, (x, y), xytext=(7, dy), textcoords="offset points", fontsize=7.8,
                        color=TEXT, va="bottom",
                        arrowprops=dict(arrowstyle="-", color="#bdbdbd", lw=0.6) if dy < 0 else None)
        ax.margins(x=0.32, y=0.18)
        ax.set_title(f"{wl}\n(cache = {avail[0]:.1%} of footprint)", fontsize=10)
        ax.set_xlabel("Byte miss ratio")
        ax.set_ylabel("Object miss ratio")
        _pct_axis(ax, "x")
        _pct_axis(ax, "y")
    for ax in axes[len(wls):]:
        ax.axis("off")
    fig.suptitle("Object vs byte miss trade-off  ·  bottom-left is better, the star is the offline bound",
                 x=0.01, ha="left", fontsize=12.5, fontweight="bold", color=TEXT)
    fig.tight_layout()
    fig.savefig(OUT / "tradeoff_omr_vs_bmr.png")
    plt.close(fig)


# ---------------------------------------------------------------------------
# 3. Multiplier sensitivity
# ---------------------------------------------------------------------------
def plot_sensitivity(sens: pd.DataFrame) -> None:
    """Paired differences vs plain SIEVE on the same trace (removes seed-to-seed level shifts)."""
    g = sens[sens.capacity_fraction == 0.05]
    col = STYLES["Size-Aware SIEVE"]["color"]
    pp = matplotlib.ticker.FuncFormatter(
        lambda v, _: "0" if abs(v) < 1e-9 else (f"{v:+.0f} pp" if abs(v - round(v)) < 1e-6 else f"{v:+.1f} pp"))
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6))
    protects = sorted(g.large_protect_hits.unique())
    p_low, p_high = protects[0], protects[-1]
    for protect, ls, mk, alpha in ((p_low, "--", "o", 0.55), (p_high, "-", "^", 1.0)):
        s = g[g.large_protect_hits == protect].sort_values("size_multiplier")
        lab = (
            "SA-SIEVE: gate only (max 1 hit)"
            if protect == 1
            else f"SA-SIEVE: gate + tiered survival (up to {protect} hits)"
        )
        for ax, m, sd in ((axes[0], "omr_delta_pp", "omr_delta_std"),
                          (axes[1], "bmr_delta_pp", "bmr_delta_std")):
            ax.fill_between(s.size_multiplier, s[m] - s[sd], s[m] + s[sd], color=col,
                            alpha=0.13 * alpha, linewidth=0)
            ax.plot(s.size_multiplier, s[m], ls, marker=mk, color=col, lw=2, label=lab, alpha=alpha,
                    markeredgecolor="white")
    for ax in axes[:2]:
        ax.axhline(0, color=STYLES["SIEVE"]["color"], lw=1.6, ls="-.", label="Plain SIEVE (zero line)")
        ax.set_xscale("log")
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}×"))
        ax.set_xlabel("Size multiplier α (× running median, log scale)")
        ax.yaxis.set_major_formatter(pp)
    axes[0].set_title("Change in object miss ratio vs SIEVE")
    axes[1].set_title("Change in byte miss ratio vs SIEVE")
    axes[0].set_ylabel("Percentage points (below 0 = better)")

    s2 = g[g.large_protect_hits == p_high].sort_values("size_multiplier")
    xs, ys = s2.bmr_delta_pp.values, s2.omr_delta_pp.values
    ax = axes[2]
    ax.axhline(0, color=GRID, lw=1)
    ax.axvline(0, color=GRID, lw=1)
    ax.plot(xs, ys, "-", color=col, lw=2, marker="^", markeredgecolor="white",
            label=f"SA-SIEVE (tiered, k_max={p_high}), α from 1.5× up to 1000×")
    ax.scatter([0], [0], marker="s", s=80, color=STYLES["SIEVE"]["color"], zorder=5,
               label="Plain SIEVE")
    for mult_label in (1.5, 4.0, 8.0, 16.0):
        sub = s2[s2.size_multiplier == mult_label]
        if not sub.empty:
            r = sub.iloc[0]
            ax.annotate(f"α={r.size_multiplier:g}×", (r.bmr_delta_pp, r.omr_delta_pp), xytext=(7, -3),
                        textcoords="offset points", fontsize=8, color=TEXT_2)
    ax.set_title("Trade-off path (paired, vs SIEVE)")
    ax.set_xlabel("Change in byte miss ratio")
    ax.set_ylabel("Change in object miss ratio")
    ax.xaxis.set_major_formatter(pp)
    ax.yaxis.set_major_formatter(pp)
    ax.legend(loc="lower left", fontsize=8)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.08))
    runs = int(g.runs.iloc[0]) if "runs" in g else 1
    fig.suptitle(f"Size-Aware SIEVE sensitivity  ·  Lognormal Web workload, cache = 5% of footprint, "
                 f"mean of {runs} seeds (band = ±1 std of the paired difference)",
                 x=0.01, ha="left", fontsize=12.5, fontweight="bold", color=TEXT)
    fig.tight_layout()
    fig.savefig(OUT / "sensitivity_threshold.png")
    plt.close(fig)


# ---------------------------------------------------------------------------
# 4. Complexity (operation counts)
# ---------------------------------------------------------------------------
def plot_complexity(cx: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    for algo in [a for a in ONLINE_ORDER if a in set(cx.algorithm)]:
        s = cx[cx.algorithm == algo].sort_values("cached_objects")
        axes[0].plot(s.cached_objects, s.ops_per_request, label=algo, **_style(algo))
        axes[2].plot(s.cached_objects, s.ns_per_request_median / 1000, label=algo, **_style(algo))
    gds = cx[cx.algorithm == "GreedyDual-Size"].sort_values("cached_objects")
    if not gds.empty and "comparisons_per_pop" in gds:
        axes[1].plot(gds.cached_objects, gds.comparisons_per_pop, label="GreedyDual-Size (measured)",
                     **_style("GreedyDual-Size"))
        axes[1].plot(gds.cached_objects, 2 * gds.log2_n, color=TEXT_2, lw=1.2, ls=":",
                     label="2 · log₂ n (theory)")
        axes[1].legend(loc="lower right")
    for ax in axes:
        ax.set_xscale("log")
        ax.set_xlabel("Objects in cache, n (log scale)")
        ax.set_ylim(bottom=0)
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{int(v):,}"))
    axes[0].set_title("Operations per request")
    axes[0].set_ylabel("Operations / request")
    axes[1].set_title("GDS: comparisons per heap pop")
    axes[1].set_ylabel("Comparisons")
    axes[2].set_title("Python wall time (median of 3, indicative)")
    axes[2].set_ylabel("µs / request")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.08))
    fig.suptitle("Time complexity check  ·  SIEVE family flat (O(1) amortized), "
                 "GreedyDual-Size eviction cost tracks log n",
                 x=0.01, ha="left", fontsize=12.5, fontweight="bold", color=TEXT)
    fig.tight_layout()
    fig.savefig(OUT / "complexity_ops_per_request.png")
    plt.close(fig)


# ---------------------------------------------------------------------------
# 5. Competitive analysis
# ---------------------------------------------------------------------------
def plot_competitive(lb: pd.DataFrame, adv: pd.DataFrame, emp: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.4))
    ax = axes[0]
    ks = sorted(lb.k.unique())
    ax.plot(ks, ks, color=TEXT_2, lw=1, ls=":", label="y = k  (bound vs demand-paging OPT)")
    ax.plot(ks, [k + 1 for k in ks], color=TEXT_2, lw=1, ls="--",
            label="y = k + 1  (bound when OPT may bypass, as ours does)")
    for algo in ["LRU", "SIEVE", "Size-Aware SIEVE", "GreedyDual-Size"]:
        s = lb[lb.algorithm == algo].sort_values("k")
        if not s.empty:
            ax.plot(s.k, s.ratio, label=algo, **_style(algo))
    ax.set_xscale("log", base=2)
    ax.set_yscale("log", base=2)
    for a in (ax.xaxis, ax.yaxis):
        a.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.set_xlabel("Cache size k (objects, log scale)")
    ax.set_ylabel("Misses / OPT misses (log scale)")
    ax.set_title("Lower bound: cyclic k+1 sequence")
    ax.legend(loc="upper left")

    ax = axes[1]
    a4 = adv[adv.rounds == adv.rounds.max()]
    caps = sorted(a4.capacity_kb.unique())
    algos = ["LRU", "SIEVE", "Size-Aware SIEVE"]
    w = 0.26
    xs = np.arange(len(caps))
    for i, algo in enumerate(algos):
        vals = [a4[(a4.capacity_kb == c) & (a4.algorithm == algo)].ratio.iloc[0] for c in caps]
        bars = ax.bar(xs + (i - 1) * w, vals, w - 0.03, color=STYLES[algo]["color"], label=algo,
                      edgecolor="white", linewidth=1.5)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.03, f"{v:.2f}", ha="center",
                    fontsize=8, color=TEXT)
    ax.axhline(2, color=TEXT_2, ls=":", lw=1)
    ax.text(-0.45, 2.04, "2 × offline bound", ha="left", fontsize=8, color=TEXT_2)
    ax.set_xticks(xs, [f"{c // 1024} MB" if c >= 1024 else f"{c} KB" for c in caps])
    ax.set_xlabel("Cache capacity")
    ax.set_ylabel("Misses / offline-bound misses")
    ax.set_ylim(0, 2.75)
    ax.set_title("Adversary for the gate: large objects requested exactly twice")
    ax.legend(loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.0))
    fig.suptitle("Competitive analysis", x=0.01, ha="left", fontsize=12.5,
                 fontweight="bold", color=TEXT)
    fig.tight_layout()
    fig.savefig(OUT / "competitive_analysis.png")
    plt.close(fig)

    # Heatmap of empirical competitive ratios (sequential single-hue ramp).
    piv = emp.pivot(index="workload", columns="algorithm", values="mean_ratio")
    piv = piv[[a for a in ONLINE_ORDER if a in piv.columns]]
    fig, ax = plt.subplots(figsize=(11, 0.55 * len(piv) + 1.8))
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list(
        "blue_seq", ["#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
    im = ax.imshow(piv.values, cmap=cmap, aspect="auto")
    ax.grid(False)
    ax.set_xticks(range(len(piv.columns)), piv.columns, rotation=0, fontsize=9)
    ax.set_yticks(range(len(piv.index)), piv.index, fontsize=9)
    vmin, vmax = np.nanmin(piv.values), np.nanmax(piv.values)
    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]):
            v = piv.values[i, j]
            dark = (v - vmin) / (vmax - vmin + 1e-9) > 0.45
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=9.5,
                    color="white" if dark else TEXT)
    ax.set_title("Empirical competitive ratio  ·  object misses ÷ offline-bound misses\n"
                 "mean over capacities and seeds, 1.00 = matches the bound, lower is better",
                 fontsize=11)
    cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02)
    cb.outline.set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / "competitive_empirical_heatmap.png")
    plt.close(fig)


def plot_all() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    summary = pd.read_csv(BENCH / "results_summary.csv")
    plot_miss_ratio_curves(summary)
    plot_tradeoff(summary)
    if (BENCH / "sensitivity_results.csv").exists():
        plot_sensitivity(pd.read_csv(BENCH / "sensitivity_results.csv"))
    if (BENCH / "complexity.csv").exists():
        plot_complexity(pd.read_csv(BENCH / "complexity.csv"))
    if (BENCH / "competitive_lower_bound.csv").exists():
        plot_competitive(pd.read_csv(BENCH / "competitive_lower_bound.csv"),
                         pd.read_csv(BENCH / "competitive_adversarial.csv"),
                         pd.read_csv(BENCH / "competitive_empirical.csv"))
    print(f"Saved plots to {OUT}")


if __name__ == "__main__":
    plot_all()
