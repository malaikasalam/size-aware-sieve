import csv
import random
from pathlib import Path
from typing import List, Tuple

Trace = List[Tuple[str, int]]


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
