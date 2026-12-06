"""
Sensitivity and overhead analysis for Size-Aware SIEVE.

1. Threshold sweep on the Lognormal Web workload (continuous sizes, so the curve is
   smooth rather than a step) at three capacities, with both survival rules
   (large_protect_hits = 1 and 2). Produces the OMR vs BMR trade-off path.
2. Ghost list size sweep.
3. Metadata overhead: measured Python bytes per cached object AND the analytical
   per-object cost for a C implementation (what the report should quote).

Outputs: benchmarks/sensitivity_results.csv, ghost_sweep.csv, metadata_overhead.csv
"""
import sys
from pathlib import Path

import pandas as pd

from src.gds import GreedyDualSizeCache
from src.lru import LRUCache
from src.sieve import SieveCache
from src.size_aware_sieve import SizeAwareSieveCache
from src.workloads import (
    generate_cdn_mixed_workload,
    generate_lognormal_web_workload,
    capacity_for_fraction,
)

OUT = Path("benchmarks")
RATIOS = [0.005, 0.01, 0.02, 0.03, 0.05, 0.075, 0.10, 0.15, 0.20, 0.30, 0.50, 1.00]


SEEDS = [42, 7, 123, 2024, 99]


def threshold_sweep(traces) -> pd.DataFrame:
    """Averaged over several seeds so the curve shows the trend, not one trace's noise."""
    raw = []
    for seed, trace in traces:
        for frac in (0.01, 0.05, 0.10):
            cap = capacity_for_fraction(trace, frac)
            base = SieveCache(cap).run_trace(trace)
            for protect in (1, 2):
                for r in RATIOS:
                    c = SizeAwareSieveCache(cap, size_threshold_ratio=r, large_protect_hits=protect)
                    st = c.run_trace(trace)
                    raw.append({
                        "seed": seed,
                        "capacity_fraction": frac,
                        "large_protect_hits": protect,
                        "threshold_ratio": r,
                        "omr_pct": st.object_miss_ratio * 100,
                        "bmr_pct": st.byte_miss_ratio * 100,
                        "sieve_omr_pct": base.object_miss_ratio * 100,
                        "sieve_bmr_pct": base.byte_miss_ratio * 100,
                        "deferred": c.ghost_bypasses,
                        "deferred_returned": c.deferred_returned,
                        "deferred_never_returned": c.deferred_never_returned,
                    })
    df = pd.DataFrame(raw)
    df["omr_delta_pp"] = df.omr_pct - df.sieve_omr_pct   # paired difference vs SIEVE on the same trace
    df["bmr_delta_pp"] = df.bmr_pct - df.sieve_bmr_pct
    keys = ["capacity_fraction", "large_protect_hits", "threshold_ratio"]
    out = df.groupby(keys).agg(
        omr_pct=("omr_pct", "mean"), omr_std=("omr_pct", "std"),
        bmr_pct=("bmr_pct", "mean"), bmr_std=("bmr_pct", "std"),
        sieve_omr_pct=("sieve_omr_pct", "mean"), sieve_bmr_pct=("sieve_bmr_pct", "mean"),
        omr_delta_pp=("omr_delta_pp", "mean"), omr_delta_std=("omr_delta_pp", "std"),
        bmr_delta_pp=("bmr_delta_pp", "mean"), bmr_delta_std=("bmr_delta_pp", "std"),
        deferred=("deferred", "mean"), deferred_returned=("deferred_returned", "mean"),
        deferred_never_returned=("deferred_never_returned", "mean"),
    ).reset_index()
    out["runs"] = len(traces)
    return out.round(3)


def ghost_sweep(trace) -> pd.DataFrame:
    cap = capacity_for_fraction(trace, 0.05)
    rows = []
    for g in (16, 64, 256, 1024, 4096, 16384):
        c = SizeAwareSieveCache(cap, size_threshold_ratio=0.05, ghost_max_entries=g)
        s = c.run_trace(trace)
        rows.append({"ghost_entries": g, "omr_pct": round(s.object_miss_ratio * 100, 2),
                     "bmr_pct": round(s.byte_miss_ratio * 100, 2),
                     "ghost_admissions": c.ghost_admissions})
    return pd.DataFrame(rows)


# Analytical metadata per cached object for a C implementation with 64-bit pointers.
# Hash table entry (key pointer + value pointer) is counted for every policy (16 B).
C_MODEL = {
    "LRU":              {"per_object_bytes": 16 + 16,     "notes": "prev/next pointers"},
    "SIEVE":            {"per_object_bytes": 16 + 16 + 1, "notes": "prev/next + 1 visited bit (1 B padded)"},
    "Size-Aware SIEVE": {"per_object_bytes": 16 + 16 + 1, "notes": "prev/next + 2-bit counter; plus ghost: 8 B per remembered key"},
    "GreedyDual-Size":  {"per_object_bytes": 16 + 8 + 8 + 4, "notes": "heap slot (priority + pointer) + index + freq"},
}


def metadata_overhead(trace, cap) -> pd.DataFrame:
    rows = []
    for p in [LRUCache(cap), SieveCache(cap), SizeAwareSieveCache(cap, 0.05), GreedyDualSizeCache(cap)]:
        p.run_trace(trace)
        if isinstance(p, GreedyDualSizeCache):
            p._compact()  # count live structure only
            n = len(p.in_cache)
            meas = (sys.getsizeof(p.in_cache) + sys.getsizeof(p.priorities) + sys.getsizeof(p.freq)
                    + sys.getsizeof(p.heap) + sum(sys.getsizeof(e) for e in p.heap))
            ghost = 0
        else:
            n = len(p.map)
            meas = sys.getsizeof(p.map) + sum(sys.getsizeof(x) for x in p.map.values())
            ghost = len(p.ghost) if isinstance(p, SizeAwareSieveCache) else 0
            if ghost:
                meas += sys.getsizeof(p.ghost)
        model = C_MODEL[p.name]
        rows.append({
            "Algorithm": p.name,
            "Cached Objects": n,
            "Ghost Keys": ghost,
            "Python bytes / object (measured)": round(meas / n, 1) if n else 0,
            "C model bytes / object": model["per_object_bytes"],
            "C model ghost bytes total": ghost * 8,
            "Notes": model["notes"],
        })
    return pd.DataFrame(rows)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    logn = generate_lognormal_web_workload(num_requests=25_000, seed=42)
    traces = [(sd, generate_lognormal_web_workload(num_requests=25_000, seed=sd)) for sd in SEEDS]

    sens = threshold_sweep(traces)
    sens.to_csv(OUT / "sensitivity_results.csv", index=False)
    print(f"=== Threshold sweep (Lognormal Web, 5% capacity, mean of {len(SEEDS)} seeds) ===")
    print(sens[sens.capacity_fraction == 0.05].to_string(index=False))

    gs = ghost_sweep(logn)
    gs.to_csv(OUT / "ghost_sweep.csv", index=False)
    print("\n=== Ghost list size ===")
    print(gs.to_string(index=False))

    cdn = generate_cdn_mixed_workload(num_requests=25_000, seed=42)
    meta = metadata_overhead(cdn, 10 * 1024 * 1024)
    meta.to_csv(OUT / "metadata_overhead.csv", index=False)
    print("\n=== Metadata overhead (CDN Mixed, 10 MB) ===")
    print(meta.to_string(index=False))


if __name__ == "__main__":
    main()
