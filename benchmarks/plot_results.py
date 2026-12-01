from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt


def plot_all() -> None:
    df = pd.read_csv("benchmarks/results.csv")
    out_dir = Path("benchmarks/plots")
    out_dir.mkdir(parents=True, exist_ok=True)

    styles = {
        "LRU": {"color": "#d62728", "marker": "o", "linestyle": "--"},
        "SIEVE": {"color": "#1f77b4", "marker": "s", "linestyle": "-."},
        "Size-Aware SIEVE": {"color": "#2ca02c", "marker": "^", "linestyle": "-"},
        "Belady's MIN": {"color": "#222222", "marker": "D", "linestyle": ":"},
    }

    for wl_name, group in df.groupby("workload"):
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
        safe_name = wl_name.lower().replace(" ", "_").replace("(", "").replace(")", "").replace("+", "")

        for algo, sub in group.groupby("algorithm"):
            st = styles.get(algo, {})
            axes[0].plot(
                sub["capacity_mb"], sub["object_miss_ratio"] * 100,
                label=algo, linewidth=2, **st
            )
            axes[1].plot(
                sub["capacity_mb"], sub["byte_miss_ratio"] * 100,
                label=algo, linewidth=2, **st
            )

        axes[0].set_title("Object Miss Ratio (Lower is Better)")
        axes[0].set_xlabel("Cache Capacity (MB)")
        axes[0].set_ylabel("Object Miss Ratio (%)")
        axes[0].grid(True, alpha=0.3)
        axes[0].legend()

        axes[1].set_title("Byte Miss Ratio (Lower is Better)")
        axes[1].set_xlabel("Cache Capacity (MB)")
        axes[1].set_ylabel("Byte Miss Ratio (%)")
        axes[1].grid(True, alpha=0.3)
        axes[1].legend()

        fig.suptitle(wl_name, fontsize=13, fontweight="bold")
        fig.tight_layout()
        fig.savefig(out_dir / f"{safe_name}.png", dpi=200)
        plt.close(fig)

    avg_tp = df.groupby("algorithm")["throughput_ops_sec"].mean().sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(7, 4))
    colors = [styles.get(a, {}).get("color", "#555") for a in avg_tp.index]
    ax.bar(avg_tp.index, avg_tp.values, color=colors)
    ax.set_title("Average Throughput (Higher is Better)")
    ax.set_ylabel("Requests / Second")
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "throughput_comparison.png", dpi=200)
    plt.close(fig)

    print(f"Saved plots to {out_dir}")


if __name__ == "__main__":
    plot_all()
