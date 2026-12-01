import csv
import sys
from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd

from src.lru import LRUCache
from src.sieve import SieveCache
from src.size_aware_sieve import SizeAwareSieveCache, AdaptiveSizeAwareSieveCache
from src.gds import GreedyDualSizeCache
from src.workloads import generate_cdn_mixed_workload, generate_zipf_variable_size


def run_threshold_sensitivity(trace, capacity_mb: int = 10) -> pd.DataFrame:
    """Sweep size threshold ratio (alpha) to map the OMR vs. BMR trade-off."""
    cap_bytes = capacity_mb * 1024 * 1024
    ratios = [0.01, 0.02, 0.05, 0.10, 0.15, 0.20]
    rows = []

    for r in ratios:
        cache = SizeAwareSieveCache(cap_bytes, size_threshold_ratio=r)
        s = cache.run_trace(trace)
        rows.append(
            {
                "threshold_pct": int(r * 100),
                "omr_pct": round(s.object_miss_ratio * 100, 2),
                "bmr_pct": round(s.byte_miss_ratio * 100, 2),
                "ghost_bypasses": cache.ghost_bypasses,
                "ghost_admissions": cache.ghost_admissions,
            }
        )
    return pd.DataFrame(rows)


def run_gds_vs_sieve_comparison(trace, capacity_mb: int = 10) -> pd.DataFrame:
    """Compare O(1) Size-Aware SIEVE variants against O(log n) GreedyDual-Size."""
    cap_bytes = capacity_mb * 1024 * 1024
    policies = [
        LRUCache(cap_bytes),
        SieveCache(cap_bytes),
        SizeAwareSieveCache(cap_bytes, size_threshold_ratio=0.05),
        AdaptiveSizeAwareSieveCache(cap_bytes, initial_ratio=0.05),
        GreedyDualSizeCache(cap_bytes),
    ]

    rows = []
    for p in policies:
        s = p.run_trace(trace)
        rows.append(
            {
                "Algorithm": s.name,
                "OMR (%)": round(s.object_miss_ratio * 100, 2),
                "BMR (%)": round(s.byte_miss_ratio * 100, 2),
                "Runtime (ms)": round(s.elapsed_sec * 1000, 2),
                "Throughput (ops/s)": int(s.throughput_ops_sec),
            }
        )
    return pd.DataFrame(rows)


def profile_metadata_overhead(trace, capacity_mb: int = 10) -> pd.DataFrame:
    """Estimate in-memory metadata footprint (bytes per cached object)."""
    cap_bytes = capacity_mb * 1024 * 1024
    policies = [
        LRUCache(cap_bytes),
        SieveCache(cap_bytes),
        SizeAwareSieveCache(cap_bytes, size_threshold_ratio=0.05),
        GreedyDualSizeCache(cap_bytes),
    ]

    rows = []
    for p in policies:
        p.run_trace(trace)
        if isinstance(p, GreedyDualSizeCache):
            num_objs = len(p.in_cache)
            meta_bytes = (
                sys.getsizeof(p.in_cache)
                + sys.getsizeof(p.priorities)
                + sys.getsizeof(p.heap)
                + sum(sys.getsizeof(e) for e in p.heap)
            )
        else:
            num_objs = len(p.map)
            meta_bytes = sys.getsizeof(p.map) + sum(sys.getsizeof(n) for n in p.map.values())
            if isinstance(p, SizeAwareSieveCache):
                meta_bytes += sys.getsizeof(p.ghost_queue) + sys.getsizeof(p.ghost_set)

        bytes_per_obj = round(meta_bytes / num_objs, 2) if num_objs else 0.0
        rows.append(
            {
                "Algorithm": p.name,
                "Cached Objects": num_objs,
                "Total Metadata (KB)": round(meta_bytes / 1024, 2),
                "Metadata / Object (B)": bytes_per_obj,
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    out_dir = Path("benchmarks/plots")
    out_dir.mkdir(parents=True, exist_ok=True)

    trace = generate_cdn_mixed_workload(num_requests=25_000, seed=42)

    # 1. Threshold Sensitivity
    sens_df = run_threshold_sensitivity(trace, capacity_mb=10)
    sens_df.to_csv("benchmarks/sensitivity_results.csv", index=False)
    print("\n=== Threshold Sensitivity (10 MB Cache, CDN Mixed) ===")
    print(sens_df.to_string(index=False))

    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.plot(sens_df["threshold_pct"], sens_df["omr_pct"], marker="o", linewidth=2, label="Object Miss Ratio (%)")
    ax.plot(sens_df["threshold_pct"], sens_df["bmr_pct"], marker="s", linewidth=2, label="Byte Miss Ratio (%)")
    ax.set_title("Size-Aware SIEVE: Threshold Sensitivity (OMR vs. BMR)")
    ax.set_xlabel("Size Threshold (% of Cache Capacity)")
    ax.set_ylabel("Miss Ratio (%)")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "sensitivity_threshold.png", dpi=200)
    plt.close(fig)

    # 2. GDS vs. SIEVE Speed & Accuracy Comparison
    comp_df = run_gds_vs_sieve_comparison(trace, capacity_mb=10)
    comp_df.to_csv("benchmarks/gds_comparison.csv", index=False)
    print("\n=== O(1) SIEVE Variants vs. O(log n) GreedyDual-Size ===")
    print(comp_df.to_string(index=False))

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    axes[0].bar(comp_df["Algorithm"], comp_df["OMR (%)"], color="#1f77b4")
    axes[0].set_title("Object Miss Ratio (%) — Lower is Better")
    axes[0].tick_params(axis="x", rotation=20)
    axes[0].grid(True, axis="y", alpha=0.3)

    axes[1].bar(comp_df["Algorithm"], comp_df["Throughput (ops/s)"], color="#2ca02c")
    axes[1].set_title("Throughput (ops/sec) — Higher is Better")
    axes[1].tick_params(axis="x", rotation=20)
    axes[1].grid(True, axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_dir / "gds_vs_sieve.png", dpi=200)
    plt.close(fig)

    # 3. Metadata Overhead
    meta_df = profile_metadata_overhead(trace, capacity_mb=10)
    meta_df.to_csv("benchmarks/metadata_overhead.csv", index=False)
    print("\n=== Metadata Overhead Profile ===")
    print(meta_df.to_string(index=False))

    print(f"\nSaved sensitivity & comparison plots to {out_dir}")


if __name__ == "__main__":
    main()