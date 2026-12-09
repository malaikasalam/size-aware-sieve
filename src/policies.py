"""
One place for policy construction, display order, colours and markers, so every
script, plot and the Streamlit app use identical names and styles.

Colours follow a fixed categorical order (validated for colour-vision deficiency
on adjacent pairs). Every series also gets a distinct marker and line style so
identity never depends on colour alone. The offline bound is neutral grey.
"""
from typing import Callable, Dict, List

from src.lru import LRUCache
from src.sieve import SieveCache
from src.size_aware_sieve import SizeAwareSieveCache, AdaptiveSizeAwareSieveCache
from src.gds import GreedyDualSizeCache

ONLINE_ORDER: List[str] = [
    "LRU",
    "SIEVE",
    "Size-Aware SIEVE",
    "Adaptive SA-SIEVE",
    "GreedyDual-Size",
    "GDSF",
]

OFFLINE_LABEL = "Offline bound"

STYLES: Dict[str, Dict[str, str]] = {
    "LRU":               {"color": "#257de0", "marker": "o", "linestyle": "--", "dash": "dash"},
    "SIEVE":             {"color": "#f47230", "marker": "s", "linestyle": "-.", "dash": "dashdot"},
    "Size-Aware SIEVE":  {"color": "#00b894", "marker": "^", "linestyle": "-",  "dash": "solid"},
    "Adaptive SA-SIEVE": {"color": "#f2a600", "marker": "v", "linestyle": (0, (5, 1, 1, 1)), "dash": "longdashdot"},
    "GreedyDual-Size":   {"color": "#ee7fac", "marker": "D", "linestyle": ":",  "dash": "dot"},
    "GDSF":              {"color": "#008a17", "marker": "P", "linestyle": (0, (3, 1)), "dash": "longdash"},
    OFFLINE_LABEL:       {"color": "#666666", "marker": "x", "linestyle": "-",  "dash": "solid"},
    "Belady MIN":        {"color": "#666666", "marker": "x", "linestyle": ":",  "dash": "dot"},
    "Belady-Size":       {"color": "#666666", "marker": "+", "linestyle": "--", "dash": "dash"},
}

PLOTLY_MARKERS = {"o": "circle", "s": "square", "^": "triangle-up", "v": "triangle-down",
                  "D": "diamond", "P": "cross", "x": "x", "+": "cross-thin"}

COMPLEXITY = {
    "LRU": "O(1)",
    "SIEVE": "O(1) amortized",
    "Size-Aware SIEVE": "O(1) amortized",
    "Adaptive SA-SIEVE": "O(1) amortized",
    "GreedyDual-Size": "O(log n)",
    "GDSF": "O(log n)",
}


def make_online_policies(
    capacity_bytes: int,
    threshold_ratio: float = 0.05,
    large_protect_hits: int = 3,
    size_multiplier: float = 4.0,
    track_deferred_keys: bool = False,
) -> List:
    return [
        LRUCache(capacity_bytes),
        SieveCache(capacity_bytes),
        SizeAwareSieveCache(
            capacity_bytes,
            size_threshold_ratio=threshold_ratio,
            large_protect_hits=large_protect_hits,
            size_multiplier=size_multiplier,
            track_deferred_keys=track_deferred_keys,
        ),
        AdaptiveSizeAwareSieveCache(
            capacity_bytes,
            initial_ratio=threshold_ratio,
            initial_multiplier=size_multiplier,
            large_protect_hits=large_protect_hits,
            track_deferred_keys=track_deferred_keys,
        ),
        GreedyDualSizeCache(capacity_bytes),
        GreedyDualSizeCache(capacity_bytes, use_frequency=True),
    ]


def plotly_dash(name: str) -> str:
    return STYLES.get(name, {}).get("dash", "solid")


def plotly_marker(name: str) -> str:
    return PLOTLY_MARKERS.get(STYLES.get(name, {}).get("marker", "o"), "circle")
