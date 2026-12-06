from typing import Any, Dict, Optional
from src.base_cache import BaseCache


class _SieveNode:
    __slots__ = ("key", "size", "visited", "prev", "next")

    def __init__(self, key: Any, size: int):
        self.key = key
        self.size = size
        self.visited = 0  # SIEVE uses 1 bit; Size-Aware SIEVE uses a 2-bit counter for large objects
        self.prev: Optional["_SieveNode"] = None
        self.next: Optional["_SieveNode"] = None


class SieveCache(BaseCache):
    """
    SIEVE (Zhang et al., NSDI 2024).
    Single FIFO queue (new objects at head), one visited bit per object, and a hand
    that moves from tail toward head. A hit only sets the bit (no list reordering).
    Each hand step either clears a bit or evicts, which gives O(1) amortized time.
    """

    def __init__(self, capacity_bytes: int, name: str = "SIEVE"):
        super().__init__(capacity_bytes, name=name)
        self.map: Dict[Any, _SieveNode] = {}
        self.head: Optional[_SieveNode] = None
        self.tail: Optional[_SieveNode] = None
        self.hand: Optional[_SieveNode] = None
        self.hand_steps = 0  # total bit-clearing steps of the hand (for amortized analysis)

    def __len__(self) -> int:
        return len(self.map)

    def _insert_head(self, node: _SieveNode) -> None:
        node.prev = None
        node.next = self.head
        if self.head is not None:
            self.head.prev = node
        else:
            self.tail = node
        self.head = node
        self.ops += 1

    def _remove_node(self, node: _SieveNode) -> None:
        if self.hand is node:
            self.hand = node.prev
        if node.prev is not None:
            node.prev.next = node.next
        else:
            self.head = node.next
        if node.next is not None:
            node.next.prev = node.prev
        else:
            self.tail = node.prev
        node.prev = None
        node.next = None
        self.ops += 1

    def _on_hit(self, node: _SieveNode) -> None:
        node.visited = 1

    def _evict_one(self) -> None:
        o = self.hand if self.hand is not None else self.tail
        if o is None:
            return
        while o.visited:
            o.visited -= 1
            self.hand_steps += 1
            self.ops += 1
            o = o.prev if o.prev is not None else self.tail
        self.hand = o.prev
        self._remove_node(o)
        del self.map[o.key]
        self.used_bytes -= o.size
        self.evictions += 1

    def _drop_stale(self, key: Any, node: _SieveNode) -> None:
        self._remove_node(node)
        del self.map[key]
        self.used_bytes -= node.size

    def _insert(self, key: Any, size: int) -> None:
        while self.used_bytes + size > self.capacity_bytes:
            self._evict_one()
        new_node = _SieveNode(key, size)
        self._insert_head(new_node)
        self.map[key] = new_node
        self.used_bytes += size

    def access(self, key: Any, size: int) -> bool:
        self.ops += 1  # hash lookup
        node = self.map.get(key)
        if node is not None and node.size == size:
            self._on_hit(node)
            self._record_hit(size)
            return True
        if node is not None:
            self._drop_stale(key, node)

        self._record_miss(size)
        if size > self.capacity_bytes:
            return False
        self._insert(key, size)
        return False
