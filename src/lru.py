from typing import Any, Dict, Optional
from src.base_cache import BaseCache


class _LRUNode:
    __slots__ = ("key", "size", "prev", "next")

    def __init__(self, key: Any, size: int):
        self.key = key
        self.size = size
        self.prev: Optional["_LRUNode"] = None
        self.next: Optional["_LRUNode"] = None


class LRUCache(BaseCache):
    """Classic LRU: hash map + doubly linked list. O(1) per request."""

    def __init__(self, capacity_bytes: int):
        super().__init__(capacity_bytes, name="LRU")
        self.map: Dict[Any, _LRUNode] = {}
        self.head: Optional[_LRUNode] = None
        self.tail: Optional[_LRUNode] = None

    def __len__(self) -> int:
        return len(self.map)

    def _insert_head(self, node: _LRUNode) -> None:
        node.prev = None
        node.next = self.head
        if self.head is not None:
            self.head.prev = node
        else:
            self.tail = node
        self.head = node
        self.ops += 1

    def _remove_node(self, node: _LRUNode) -> None:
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

    def _evict_tail(self) -> None:
        if self.tail is None:
            return
        victim = self.tail
        self._remove_node(victim)
        del self.map[victim.key]
        self.used_bytes -= victim.size
        self.evictions += 1

    def access(self, key: Any, size: int) -> bool:
        self.ops += 1  # hash lookup
        node = self.map.get(key)
        if node is not None and node.size == size:
            self._remove_node(node)
            self._insert_head(node)
            self._record_hit(size)
            return True
        if node is not None:  # size changed: drop the stale version
            self._remove_node(node)
            del self.map[key]
            self.used_bytes -= node.size

        self._record_miss(size)
        if size > self.capacity_bytes:
            return False

        while self.used_bytes + size > self.capacity_bytes:
            self._evict_tail()

        new_node = _LRUNode(key, size)
        self._insert_head(new_node)
        self.map[key] = new_node
        self.used_bytes += size
        return False
