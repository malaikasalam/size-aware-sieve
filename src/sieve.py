from typing import Any, Dict, Optional
from src.base_cache import BaseCache


class _SieveNode:
    __slots__ = ("key", "size", "visited", "prev", "next")

    def __init__(self, key: Any, size: int):
        self.key = key
        self.size = size
        self.visited = False
        self.prev: Optional["_SieveNode"] = None
        self.next: Optional["_SieveNode"] = None


class SieveCache(BaseCache):
    def __init__(self, capacity_bytes: int, name: str = "SIEVE"):
        super().__init__(capacity_bytes, name=name)
        self.map: Dict[Any, _SieveNode] = {}
        self.head: Optional[_SieveNode] = None
        self.tail: Optional[_SieveNode] = None
        self.hand: Optional[_SieveNode] = None

    def _insert_head(self, node: _SieveNode) -> None:
        node.prev = None
        node.next = self.head
        if self.head is not None:
            self.head.prev = node
        else:
            self.tail = node
        self.head = node

    def _remove_node(self, node: _SieveNode) -> None:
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

    def _evict_one(self) -> None:
        o = self.hand if self.hand is not None else self.tail
        if o is None:
            return
        while o.visited:
            o.visited = False
            o = o.prev if o.prev is not None else self.tail
        self.hand = o.prev
        self._remove_node(o)
        del self.map[o.key]
        self.used_bytes -= o.size
        self.evictions += 1

    def access(self, key: Any, size: int) -> bool:
        node = self.map.get(key)
        if node is not None:
            node.visited = True
            self._record_hit(size)
            return True

        self._record_miss(size)
        if size > self.capacity_bytes:
            return False

        while self.used_bytes + size > self.capacity_bytes:
            self._evict_one()

        new_node = _SieveNode(key, size)
        self._insert_head(new_node)
        self.map[key] = new_node
        self.used_bytes += size
        return False
