import csv
import math
import random
from pathlib import Path
from typing import Dict, List, Tuple

Trace = List[Tuple[str, int]]

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
TWITTER_TRACE = DATA_DIR / "twitter_cluster52_100k.csv"
WIKI_CDN_TRACE = DATA_DIR / "wiki_cdn_100k.csv"


def _zipf_cdf(n: int, alpha: float) -> List[float]:
    weights = [1.0 / ((i + 1) ** alpha) for i in range(n)]
    total = sum(weights)
    cdf = []
    running = 0.0
    for w in weights:
        running += w / total
        cdf.append(running)
    cdf[-1] = 1.0
    return cdf


def _sample_zipf(cdf: List[float], rng: random.Random) -> int:
    u = rng.random()
    lo, hi = 0, len(cdf) - 1
    while lo < hi:
        mid = (lo + hi) // 2
        if cdf[mid] < u:
            lo = mid + 1
        else:
            hi = mid
    return lo


# ---------------------------------------------------------------------------
# Trace properties
# ---------------------------------------------------------------------------
def footprint_bytes(trace: Trace) -> int:
    """Total size of all distinct objects (the working-set size)."""
    seen: Dict[Tuple[str, int], int] = {}
    for key, size in trace:
        seen[(key, size)] = size
    return sum(seen.values())


def capacity_for_fraction(trace: Trace, fraction: float) -> int:
    """Cache capacity as a fraction of the trace footprint (e.g. 0.01 = 1%)."""
    return max(1, int(footprint_bytes(trace) * fraction))


def one_hit_wonder_ratio(trace: Trace) -> float:
    """Fraction of distinct objects requested exactly once."""
    counts: Dict[str, int] = {}
    for key, _ in trace:
        counts[key] = counts.get(key, 0) + 1
    return sum(1 for c in counts.values() if c == 1) / len(counts) if counts else 0.0


# ---------------------------------------------------------------------------
# Synthetic workloads
# ---------------------------------------------------------------------------
def generate_zipf_variable_size(
    num_requests: int = 20_000,
    num_objects: int = 2_000,
    alpha: float = 0.9,
    seed: int = 42,
) -> Trace:
    rng = random.Random(seed)
    cdf = _zipf_cdf(num_objects, alpha)
    sizes = {}
    for i in range(num_objects):
        if rng.random() < 0.90:
            sizes[f"obj_{i}"] = rng.randint(4_096, 32_768)
        else:
            sizes[f"obj_{i}"] = rng.randint(262_144, 2_097_152)

    trace: Trace = []
    for _ in range(num_requests):
        idx = _sample_zipf(cdf, rng)
        key = f"obj_{idx}"
        trace.append((key, sizes[key]))
    return trace


def generate_cdn_mixed_workload(
    num_requests: int = 20_000,
    hot_small_objects: int = 1_000,
    large_one_hit_prob: float = 0.04,
    hot_large_prob: float = 0.01,
    seed: int = 42,
) -> Trace:
    rng = random.Random(seed)
    small_cdf = _zipf_cdf(hot_small_objects, alpha=0.85)
    small_sizes = {f"small_{i}": rng.randint(5_120, 20_480) for i in range(hot_small_objects)}
    hot_large_sizes = {f"hot_large_{i}": rng.randint(524_288, 2_097_152) for i in range(15)}

    trace: Trace = []
    one_hit_counter = 0
    for _ in range(num_requests):
        r = rng.random()
        if r < large_one_hit_prob:
            key = f"once_large_{one_hit_counter}"
            one_hit_counter += 1
            size = rng.randint(524_288, 2_097_152)
            trace.append((key, size))
        elif r < large_one_hit_prob + hot_large_prob:
            key = f"hot_large_{rng.randint(0, 14)}"
            trace.append((key, hot_large_sizes[key]))
        else:
            idx = _sample_zipf(small_cdf, rng)
            key = f"small_{idx}"
            trace.append((key, small_sizes[key]))
    return trace


def generate_scan_burst_workload(
    num_requests: int = 20_000,
    hot_objects: int = 800,
    burst_interval: int = 4_000,
    burst_length: int = 400,
    seed: int = 42,
) -> Trace:
    rng = random.Random(seed)
    cdf = _zipf_cdf(hot_objects, alpha=0.95)
    hot_sizes = {f"hot_{i}": rng.randint(4_096, 24_576) for i in range(hot_objects)}

    trace: Trace = []
    scan_id = 0
    step = 0
    while len(trace) < num_requests:
        if step > 0 and step % burst_interval == 0:
            for _ in range(min(burst_length, num_requests - len(trace))):
                trace.append((f"scan_{scan_id}", rng.randint(131_072, 1_048_576)))
                scan_id += 1
        else:
            idx = _sample_zipf(cdf, rng)
            key = f"hot_{idx}"
            trace.append((key, hot_sizes[key]))
        step += 1
    return trace[:num_requests]


def generate_lognormal_web_workload(
    num_requests: int = 20_000,
    num_objects: int = 5_000,
    alpha: float = 0.8,
    median_bytes: int = 16_384,
    sigma: float = 1.6,
    seed: int = 42,
) -> Trace:
    """
    Zipf popularity with heavy-tailed (lognormal) object sizes, the shape usually
    reported for real web/CDN objects. Sizes are continuous, so sweeping the
    Size-Aware SIEVE threshold produces a smooth trade-off curve (not a step).
    Popularity and size are independent.
    """
    rng = random.Random(seed)
    cdf = _zipf_cdf(num_objects, alpha)
    mu = math.log(median_bytes)
    sizes = {}
    for i in range(num_objects):
        s = int(rng.lognormvariate(mu, sigma))
        sizes[f"web_{i}"] = min(max(s, 256), 8 * 1024 * 1024)
    order = list(range(num_objects))
    rng.shuffle(order)  # popularity rank is independent of object id
    trace: Trace = []
    for _ in range(num_requests):
        key = f"web_{order[_sample_zipf(cdf, rng)]}"
        trace.append((key, sizes[key]))
    return trace


def generate_phase_shift_workload(
    num_requests: int = 20_000,
    hot_small_objects: int = 1_000,
    seed: int = 42,
) -> Trace:
    """
    Phase 1 (first half): large objects are one-time downloads (gate should be strict).
    Phase 2 (second half): a small set of large objects becomes very popular (e.g. a
    lecture video everyone opens). A static gate keeps charging an extra miss; the
    adaptive threshold should notice the high ghost-hit rate and relax.
    """
    rng = random.Random(seed)
    small_cdf = _zipf_cdf(hot_small_objects, alpha=0.85)
    small_sizes = {f"small_{i}": rng.randint(5_120, 20_480) for i in range(hot_small_objects)}
    pop_large = {f"popular_large_{i}": rng.randint(524_288, 1_572_864) for i in range(40)}
    half = num_requests // 2
    trace: Trace = []
    once = 0
    for t in range(num_requests):
        r = rng.random()
        if t < half and r < 0.05:
            trace.append((f"once_large_{once}", rng.randint(524_288, 2_097_152)))
            once += 1
        elif t >= half and r < 0.08:
            key = f"popular_large_{rng.randint(0, 39)}"
            trace.append((key, pop_large[key]))
        else:
            key = f"small_{_sample_zipf(small_cdf, rng)}"
            trace.append((key, small_sizes[key]))
    return trace


def generate_adversarial_twice(
    capacity_bytes: int,
    rounds: int = 200,
    threshold_ratio: float = 0.05,
    seed: int = 42,
) -> Trace:
    """
    Adversarial input for Size-Aware SIEVE. A tiny hot set of small objects (always
    cached) plus a stream of large objects, each requested exactly TWICE, close together.
    Each large object is just above the gate threshold (1.2 x T).

      SIEVE / LRU / OPT : 1 miss + 1 hit per large object
      Size-Aware SIEVE  : 2 misses per large object (first deferred by the gate,
                          second admits an object that is never used again)

    So on this family SA-SIEVE makes about twice as many misses as OPT and SIEVE,
    which shows the gate's worst-case price.
    """
    rng = random.Random(seed)
    small = 4_096
    n_small = 8
    large = max(small + 1, int(capacity_bytes * threshold_ratio * 1.2))
    trace: Trace = []
    for r in range(rounds):
        for _ in range(4):
            trace.append((f"s_{rng.randrange(n_small)}", small))
        key = f"L_{r}"
        trace.append((key, large))
        trace.append((f"s_{rng.randrange(n_small)}", small))
        trace.append((key, large))
    return trace


# ---------------------------------------------------------------------------
# Real traces
# ---------------------------------------------------------------------------
def load_csv_trace(
    filepath: str,
    key_col: int = 0,
    size_col: int = 1,
    has_header: bool = True,
    max_requests: int = 100_000,
) -> Trace:
    path = Path(filepath)
    if not path.exists():
        raise FileNotFoundError(f"Trace file not found: {filepath}")
    trace: Trace = []
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        if has_header:
            next(reader, None)
        for row in reader:
            if len(row) <= max(key_col, size_col):
                continue
            key = row[key_col].strip()
            try:
                size = int(float(row[size_col].strip()))
            except ValueError:
                continue
            if size > 0:
                trace.append((key, size))
            if len(trace) >= max_requests:
                break
    return trace


def load_twitter_trace(max_requests: int = 100_000) -> Trace:
    """
    First 100k requests of Twitter production cache trace cluster52 (Yang et al.,
    OSDI 2020), as shipped in the libCacheSim repository (Apache-2.0). Real,
    variable-size key-value objects (tens of bytes to a few KB).
    """
    return load_csv_trace(str(TWITTER_TRACE), max_requests=max_requests)


def load_wiki_cdn_trace(max_requests: int = 100_000) -> Trace:
    """
    First 100k requests of the Wikimedia 2019 Upload CDN production trace
    (`wiki_2019u.oracleGeneral.zst`, CMU PDL / libCacheSim cache datasets).
    Real heavy-tailed CDN media workload: 9.5 KB median up to 27.3 MB files,
    ~3.87 GB working-set footprint, >90% one-hit wonders.
    """
    return load_csv_trace(str(WIKI_CDN_TRACE), max_requests=max_requests)


WORKLOADS = {
    "CDN Mixed (Small Hot + Large One-Hits)": generate_cdn_mixed_workload,
    "Zipfian Variable-Size": generate_zipf_variable_size,
    "Sequential Scan Bursts": generate_scan_burst_workload,
    "Lognormal Web Sizes": generate_lognormal_web_workload,
    "Phase Shift (Large Objects Turn Hot)": generate_phase_shift_workload,
}
