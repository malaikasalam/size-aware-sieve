"""
Main trace-driven evaluation.

* Capacity is expressed as a fraction of each trace's footprint (distinct bytes),
  matching how the literature (and our proposal) reports results.
* Synthetic workloads are generated with several seeds; we report mean and std.
* The Twitter production trace (real, variable-size) is included.
* Every row stores the best offline bound for the same (trace, capacity), so the
  empirical competitive ratio (misses / offline misses) can be computed.

Output: benchmarks/results.csv (one row per run) and benchmarks/results_summary.csv
"""
import csv
import time
from pathlib import Path
from statistics import mean, pstdev

from src.belady_min import BeladyMinCache, BeladySizeCache
from src.policies import make_online_policies, OFFLINE_LABEL
from src.workloads import WORKLOADS, footprint_bytes, load_twitter_trace, load_wiki_cdn_trace

SEEDS = [42, 7, 123, 2024, 99]
NUM_REQUESTS = 25_000
FRACTIONS = [0.005, 0.01, 0.02, 0.05, 0.10, 0.20]
REAL_FRACTIONS = [0.005, 0.01, 0.02, 0.05, 0.10]
OUT_DIR = Path("benchmarks")


def evaluate(wl_name: str, seed, trace, fractions, rows) -> None:
    fp = footprint_bytes(trace)
    for frac in fractions:
        cap = max(1, int(fp * frac))
        mn = BeladyMinCache(cap).run_trace(trace)
        bs = BeladySizeCache(cap).run_trace(trace)
        bound_omr = min(mn.object_miss_ratio, bs.object_miss_ratio)
        bound_bmr = min(mn.byte_miss_ratio, bs.byte_miss_ratio)
        bound_obj_misses = min(mn.object_misses, bs.object_misses)
        bound_byte_misses = min(mn.byte_misses, bs.byte_misses)

        stats_list = [p.run_trace(trace) for p in make_online_policies(cap)]
        for s in stats_list + [mn, bs]:
            rows.append({
                "workload": wl_name,
                "seed": seed,
                "capacity_fraction": frac,
                "capacity_bytes": cap,
                "algorithm": s.name,
                "object_miss_ratio": round(s.object_miss_ratio, 6),
                "byte_miss_ratio": round(s.byte_miss_ratio, 6),
                "evictions": s.evictions,
                "ops_per_request": round(s.ops_per_request, 4),
                "elapsed_sec": round(s.elapsed_sec, 6),
                "bound_omr": round(bound_omr, 6),
                "bound_bmr": round(bound_bmr, 6),
                "competitive_ratio_obj": round(s.object_misses / bound_obj_misses, 4) if bound_obj_misses else 1.0,
                "competitive_ratio_byte": round(s.byte_misses / bound_byte_misses, 4) if bound_byte_misses else 1.0,
            })
        best_online = min(s.object_miss_ratio for s in stats_list)
        flag = "  <-- CHECK: online beat the offline bound" if best_online < bound_omr - 1e-9 else ""
        print(f"  {wl_name[:28]:<28} seed={seed!s:<5} cap={frac:>5.1%}  "
              f"bound OMR={bound_omr:6.2%}  best online={best_online:6.2%}{flag}")


def summarize(rows):
    groups = {}
    for r in rows:
        k = (r["workload"], r["capacity_fraction"], r["algorithm"])
        groups.setdefault(k, []).append(r)
    out = []
    for (wl, frac, algo), rs in groups.items():
        def m(col):
            vals = [x[col] for x in rs]
            return mean(vals), (pstdev(vals) if len(vals) > 1 else 0.0)
        omr, omr_sd = m("object_miss_ratio")
        bmr, bmr_sd = m("byte_miss_ratio")
        cro, _ = m("competitive_ratio_obj")
        opr, _ = m("ops_per_request")
        bo, _ = m("bound_omr")
        bb, _ = m("bound_bmr")
        out.append({
            "workload": wl, "capacity_fraction": frac, "algorithm": algo, "runs": len(rs),
            "omr_mean": round(omr, 6), "omr_std": round(omr_sd, 6),
            "bmr_mean": round(bmr, 6), "bmr_std": round(bmr_sd, 6),
            "bound_omr": round(bo, 6), "bound_bmr": round(bb, 6),
            "competitive_ratio_obj": round(cro, 4), "ops_per_request": round(opr, 4),
        })
    return out


def write_csv(path: Path, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def run_all_experiments() -> None:
    t0 = time.perf_counter()
    rows = []
    for wl_name, gen in WORKLOADS.items():
        print(f"\n=== {wl_name} ===")
        for seed in SEEDS:
            evaluate(wl_name, seed, gen(num_requests=NUM_REQUESTS, seed=seed), FRACTIONS, rows)

    print("\n=== Twitter cluster52 (real production trace, 100k requests) ===")
    evaluate("Twitter cluster52 (real)", "real", load_twitter_trace(), REAL_FRACTIONS, rows)

    print("\n=== Wikipedia 2019 CDN (real production trace, 100k requests) ===")
    evaluate("Wikipedia 2019 CDN (real)", "real", load_wiki_cdn_trace(), REAL_FRACTIONS, rows)

    write_csv(OUT_DIR / "results.csv", rows)
    write_csv(OUT_DIR / "results_summary.csv", summarize(rows))
    print(f"\nSaved {len(rows)} rows to {OUT_DIR}/results.csv and results_summary.csv "
          f"in {time.perf_counter() - t0:.0f} s")


if __name__ == "__main__":
    run_all_experiments()
