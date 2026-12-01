import csv
from pathlib import Path
from src.lru import LRUCache
from src.sieve import SieveCache
from src.size_aware_sieve import SizeAwareSieveCache
from src.belady_min import BeladyMinCache
from src.workloads import (
    generate_zipf_variable_size,
    generate_cdn_mixed_workload,
    generate_scan_burst_workload,
)


def run_all_experiments() -> None:
    workloads = {
        "CDN Mixed (Small Hot + Large One-Hits)": generate_cdn_mixed_workload(num_requests=25_000),
        "Zipfian Variable-Size": generate_zipf_variable_size(num_requests=25_000),
        "Sequential Scan Bursts": generate_scan_burst_workload(num_requests=25_000),
    }

    capacities_mb = [2, 5, 10, 20, 40]
    rows = []

    for wl_name, trace in workloads.items():
        print(f"\n=== Workload: {wl_name} ({len(trace):,} requests) ===")
        for cap_mb in capacities_mb:
            cap_bytes = cap_mb * 1024 * 1024
            policies = [
                LRUCache(cap_bytes),
                SieveCache(cap_bytes),
                SizeAwareSieveCache(cap_bytes, size_threshold_ratio=0.05),
                BeladyMinCache(cap_bytes),
            ]
            for policy in policies:
                stats = policy.run_trace(trace)
                rows.append({
                    "workload": wl_name,
                    "capacity_mb": cap_mb,
                    "algorithm": stats.name,
                    "object_miss_ratio": round(stats.object_miss_ratio, 6),
                    "byte_miss_ratio": round(stats.byte_miss_ratio, 6),
                    "evictions": stats.evictions,
                    "elapsed_sec": round(stats.elapsed_sec, 6),
                    "throughput_ops_sec": round(stats.throughput_ops_sec, 2),
                })
                print(
                    f"  Cap={cap_mb:>2}MB | {stats.name:<18} | "
                    f"OMR={stats.object_miss_ratio:>6.2%} | "
                    f"BMR={stats.byte_miss_ratio:>6.2%} | "
                    f"Time={stats.elapsed_sec*1000:>6.1f}ms"
                )

    out_path = Path("benchmarks/results.csv")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nSaved experiment results to {out_path}")


if __name__ == "__main__":
    run_all_experiments()
