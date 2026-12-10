"""
Competitive analysis experiments.

Part A  Classic lower bound (equal sizes, k = cache size in objects).
        Request a cycle of k+1 objects. LRU, FIFO and SIEVE miss on EVERY request,
        while Belady's MIN misses about once every k requests. The ratio grows
        linearly with k, illustrating that no deterministic online policy can be
        better than k-competitive (Sleator and Tarjan, 1985).

Part B  Adversarial family for Size-Aware SIEVE (variable sizes).
        Large objects just above the gate threshold, each requested exactly twice.
        SA-SIEVE pays 2 misses per large object while SIEVE and the offline bound pay
        1, so SA-SIEVE / OPT tends to 2 while SIEVE / OPT stays near 1. This is the
        worst-case price of the admission gate.

Part C  Empirical competitive ratios on all workloads (from results.csv).

Outputs: benchmarks/competitive_lower_bound.csv, competitive_adversarial.csv,
         competitive_empirical.csv
"""
import csv
from pathlib import Path

from src.lru import LRUCache
from src.sieve import SieveCache
from src.size_aware_sieve import SizeAwareSieveCache
from src.gds import GreedyDualSizeCache
from src.belady_min import BeladyMinCache, offline_bound
from src.workloads import generate_adversarial_twice

OUT = Path("benchmarks")


def write(path: Path, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def part_a():
    rows = []
    print("Part A: cyclic k+1 sequence (equal sizes)")
    for k in [4, 8, 16, 32, 64, 128]:
        trace = [(f"p{i % (k + 1)}", 1) for i in range(1000 * (k + 1))]
        opt = BeladyMinCache(k).run_trace(trace).object_misses
        for p in [LRUCache(k), SieveCache(k), SizeAwareSieveCache(k), GreedyDualSizeCache(k)]:
            m = p.run_trace(trace).object_misses
            rows.append({"k": k, "algorithm": p.name, "misses": m, "opt_misses": opt,
                         "ratio": round(m / opt, 3)})
            print(f"  k={k:>4} {p.name:<16} misses={m:>6} OPT={opt:>5} ratio={m / opt:6.2f}")
    write(OUT / "competitive_lower_bound.csv", rows)


def part_b():
    rows = []
    print("\nPart B: twice-requested large objects (adversary for the gate)")
    for cap_kb in [512, 1024, 4096, 16384]:
        cap = cap_kb * 1024
        for rounds in [50, 100, 200, 400]:
            trace = generate_adversarial_twice(cap, rounds=rounds)
            b = offline_bound(trace, cap)
            opt_misses = round(b["object_miss_ratio"] * len(trace))
            for p in [LRUCache(cap), SieveCache(cap), SizeAwareSieveCache(cap, 0.05)]:
                m = p.run_trace(trace).object_misses
                rows.append({"capacity_kb": cap_kb, "rounds": rounds, "algorithm": p.name,
                             "misses": m, "opt_misses": opt_misses,
                             "ratio": round(m / opt_misses, 3)})
            if rounds == 400:
                print(f"  C={cap_kb:>6} KB  " + "  ".join(
                    f"{r['algorithm']}={r['ratio']:.2f}" for r in rows[-3:]))
    write(OUT / "competitive_adversarial.csv", rows)


def part_c():
    src = OUT / "results.csv"
    if not src.exists():
        print("\nPart C skipped: run run_experiments.py first")
        return
    with src.open() as f:
        data = list(csv.DictReader(f))
    groups = {}
    for r in data:
        if r["algorithm"] in ("Belady MIN", "Belady-Size"):
            continue
        groups.setdefault((r["workload"], r["algorithm"]), []).append(float(r["competitive_ratio_obj"]))
    rows = [{"workload": wl, "algorithm": a, "mean_ratio": round(sum(v) / len(v), 3),
             "worst_ratio": round(max(v), 3)} for (wl, a), v in groups.items()]
    write(OUT / "competitive_empirical.csv", rows)
    print(f"\nPart C: saved empirical ratios for {len(rows)} (workload, algorithm) pairs")


if __name__ == "__main__":
    part_a()
    part_b()
    part_c()
