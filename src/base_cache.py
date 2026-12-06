from abc import ABC, abstractmethod
from dataclasses import dataclass
import time
from typing import Any, Iterable, Tuple


@dataclass
class CacheStats:
    name: str
    capacity_bytes: int
    total_requests: int
    object_hits: int
    object_misses: int
    total_bytes_requested: int
    byte_hits: int
    byte_misses: int
    evictions: int
    elapsed_sec: float
    ops: int = 0  # elementary steps (pointer moves, hand steps, heap operations)

    @property
    def object_hit_ratio(self) -> float:
        return self.object_hits / self.total_requests if self.total_requests else 0.0

    @property
    def object_miss_ratio(self) -> float:
        return self.object_misses / self.total_requests if self.total_requests else 0.0

    @property
    def byte_hit_ratio(self) -> float:
        return self.byte_hits / self.total_bytes_requested if self.total_bytes_requested else 0.0

    @property
    def byte_miss_ratio(self) -> float:
        return self.byte_misses / self.total_bytes_requested if self.total_bytes_requested else 0.0

    @property
    def throughput_ops_sec(self) -> float:
        return self.total_requests / self.elapsed_sec if self.elapsed_sec > 0 else 0.0

    @property
    def ops_per_request(self) -> float:
        return self.ops / self.total_requests if self.total_requests else 0.0


class BaseCache(ABC):
    """
    Common bookkeeping for every policy.

    Size-change rule (matches common CDN simulators): if a cached key is requested
    with a different size, the object is treated as a new version. The old copy is
    removed and the request is counted as a miss.

    `ops` counts elementary steps so that complexity claims can be checked without
    relying on noisy Python wall-clock timing.
    """

    def __init__(self, capacity_bytes: int, name: str):
        if capacity_bytes <= 0:
            raise ValueError("capacity_bytes must be positive")
        self.capacity_bytes = capacity_bytes
        self.name = name
        self.used_bytes = 0
        self.total_requests = 0
        self.object_hits = 0
        self.object_misses = 0
        self.total_bytes_requested = 0
        self.byte_hits = 0
        self.byte_misses = 0
        self.evictions = 0
        self.elapsed_sec = 0.0
        self.ops = 0

    @abstractmethod
    def access(self, key: Any, size: int) -> bool:
        raise NotImplementedError

    def __len__(self) -> int:
        return 0

    def _record_hit(self, size: int) -> None:
        self.total_requests += 1
        self.object_hits += 1
        self.total_bytes_requested += size
        self.byte_hits += size

    def _record_miss(self, size: int) -> None:
        self.total_requests += 1
        self.object_misses += 1
        self.total_bytes_requested += size
        self.byte_misses += size

    def run_trace(self, trace: Iterable[Tuple[Any, int]]) -> CacheStats:
        start = time.perf_counter()
        for key, size in trace:
            self.access(key, size)
        self.elapsed_sec += time.perf_counter() - start
        return self.get_stats()

    def get_stats(self) -> CacheStats:
        return CacheStats(
            name=self.name,
            capacity_bytes=self.capacity_bytes,
            total_requests=self.total_requests,
            object_hits=self.object_hits,
            object_misses=self.object_misses,
            total_bytes_requested=self.total_bytes_requested,
            byte_hits=self.byte_hits,
            byte_misses=self.byte_misses,
            evictions=self.evictions,
            elapsed_sec=self.elapsed_sec,
            ops=self.ops,
        )
