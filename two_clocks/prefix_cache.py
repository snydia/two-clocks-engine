"""Chunk-aligned prefix KV trie (DESIGN C.3, F.1).

Keys are the exact 128-token chunk tuples, so a dict lookup can never return a
false hit: Python compares the full tuple after hashing.  A terminal partial
node holds fewer than 128 tokens and only matches a prompt whose final chunk
has that same length.  Only prompt chunk KV is stored; decode KV is never
shared.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

import torch

from two_clocks.constants import CHUNK


@dataclass(eq=False)
class TrieNode:
    """One chunk-aligned prefix node."""

    key: tuple[int, ...]
    start: int
    kv: torch.Tensor
    first_token: torch.Tensor | None
    parent: "TrieNode | None"
    children: dict[tuple[int, ...], "TrieNode"] = field(default_factory=dict)
    refcount: int = 0
    last_used: int = 0
    nbytes: int = 0


class PrefixTrie:
    """Chunk-aligned prefix trie with LRU leaf eviction."""

    def __init__(self, budget_bytes: int, enabled: bool = True) -> None:
        self.budget_bytes = int(budget_bytes)
        self.enabled = bool(enabled)
        self._root_children: dict[tuple[int, ...], TrieNode] = {}
        self._nodes: list[TrieNode] = []
        self._bytes = 0
        self._peak = 0
        self.evictions = 0

    # -- lookup -------------------------------------------------------------

    def match(
        self,
        prompt: Sequence[int],
        from_node: TrieNode | None = None,
        from_chunk: int = 0,
        step: int = 0,
    ) -> list[TrieNode]:
        """Return the run of matching chunk nodes starting at ``from_chunk``.

        A node matches only when its exact token tuple equals the real prompt
        chunk and its recorded start equals ``from_chunk * CHUNK``.  A partial
        final node therefore cannot match a full 128-token chunk.
        """
        if not self.enabled:
            return []
        node = from_node
        children = self._root_children if node is None else node.children
        chunk_index = int(from_chunk)
        total = len(prompt)
        matched: list[TrieNode] = []

        while chunk_index * CHUNK < total:
            start = chunk_index * CHUNK
            end = min(start + CHUNK, total)
            key = tuple(int(token) for token in prompt[start:end])
            child = children.get(key)
            if child is None:
                break
            if child.start != start or len(child.key) != end - start:
                break
            matched.append(child)
            node = child
            children = child.children
            chunk_index += 1

        for found in matched:
            found.last_used = int(step)
        return matched

    # -- mutation -----------------------------------------------------------

    def insert(
        self,
        parent: TrieNode | None,
        key: tuple[int, ...],
        kv: torch.Tensor,
        first_token: torch.Tensor | None,
        step: int,
    ) -> TrieNode:
        """Insert (or return) one chunk node under ``parent``."""
        key = tuple(int(token) for token in key)
        if not self.enabled:
            return TrieNode(
                key=key,
                start=0 if parent is None else parent.start + len(parent.key),
                kv=kv,
                first_token=first_token,
                parent=parent,
            )

        children = self._root_children if parent is None else parent.children
        existing = children.get(key)
        if existing is not None:
            existing.last_used = int(step)
            if first_token is not None:
                existing.first_token = first_token
            return existing

        start = 0 if parent is None else parent.start + len(parent.key)
        nbytes = 0
        if isinstance(kv, torch.Tensor):
            nbytes = int(kv.numel() * kv.element_size())
        node = TrieNode(
            key=key,
            start=start,
            kv=kv,
            first_token=first_token,
            parent=parent,
            last_used=int(step),
            nbytes=nbytes,
        )
        children[key] = node
        self._nodes.append(node)
        self._bytes += nbytes
        self._peak = max(self._peak, self._bytes)
        if self._bytes > self.budget_bytes:
            self.evict_if_needed()
        return node

    def pin(self, nodes: Iterable[TrieNode]) -> None:
        for node in nodes:
            node.refcount += 1

    def unpin(self, nodes: Iterable[TrieNode]) -> None:
        for node in nodes:
            node.refcount = max(0, node.refcount - 1)

    def evict_if_needed(self) -> int:
        """Evict least-recently-used unpinned leaf nodes until under budget."""
        evicted = 0
        while self._bytes > self.budget_bytes:
            victim_index = -1
            victim_key = (0, 0)
            for index, node in enumerate(self._nodes):
                if node.refcount != 0 or node.children:
                    continue
                sort_key = (node.last_used, index)
                if victim_index < 0 or sort_key < victim_key:
                    victim_index = index
                    victim_key = sort_key
            if victim_index < 0:
                break
            victim = self._nodes.pop(victim_index)
            children = (
                self._root_children if victim.parent is None else victim.parent.children
            )
            children.pop(victim.key, None)
            self._bytes -= victim.nbytes
            self.evictions += 1
            evicted += 1
        return evicted

    def stats(self) -> dict[str, int]:
        return {
            "nodes": len(self._nodes),
            "bytes": self._bytes,
            "peak": self._peak,
        }
