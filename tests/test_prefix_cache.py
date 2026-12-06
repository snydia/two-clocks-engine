"""Chunk-aligned prefix trie (DESIGN C.3, F.1)."""

from __future__ import annotations

import torch

from two_clocks.constants import CHUNK
from two_clocks.prefix_cache import PrefixTrie


def _kv(length: int, fill: float = 0.0) -> torch.Tensor:
    """A small stand-in node payload ``[L, 2, Hkv, len, D]``."""
    return torch.full((2, 2, 2, length, 4), fill, dtype=torch.float32)


def _tokens(base: int, length: int) -> list[int]:
    return [base + index for index in range(length)]


def _chain(trie: PrefixTrie, chunks: list[list[int]], step: int = 0):
    nodes = []
    parent = None
    for chunk in chunks:
        node = trie.insert(parent, tuple(chunk), _kv(len(chunk)), None, step)
        nodes.append(node)
        parent = node
    return nodes


def test_a_full_key_hit_matches_every_chunk() -> None:
    trie = PrefixTrie(1 << 30)
    chunks = [_tokens(0, CHUNK), _tokens(CHUNK, CHUNK), _tokens(2 * CHUNK, 40)]
    nodes = _chain(trie, chunks)

    prompt = [token for chunk in chunks for token in chunk]
    matched = trie.match(prompt)

    assert matched == nodes
    assert [node.start for node in matched] == [0, CHUNK, 2 * CHUNK]


def test_a_near_match_returns_only_the_shared_earlier_chunks() -> None:
    trie = PrefixTrie(1 << 30)
    first = _tokens(0, CHUNK)
    second = _tokens(CHUNK, CHUNK)
    third = _tokens(2 * CHUNK, CHUNK)
    nodes = _chain(trie, [first, second, third])

    other_second = list(second)
    other_second[7] += 1
    near = first + other_second + third

    assert trie.match(near) == [nodes[0]]


def test_terminal_partial_node_does_not_match_a_full_chunk() -> None:
    trie = PrefixTrie(1 << 30)
    partial = _tokens(0, 72)
    trie.insert(None, tuple(partial), _kv(len(partial)), None, 0)

    # The prompt's first 128-token chunk starts with the 72-token partial key.
    full_chunk = partial + _tokens(500, CHUNK - len(partial))
    assert trie.match(full_chunk) == []

    # And a full 128-token node cannot satisfy a 72-token final chunk.
    other = PrefixTrie(1 << 30)
    full = _tokens(0, CHUNK)
    other.insert(None, tuple(full), _kv(CHUNK), None, 0)
    assert other.match(partial) == []
    assert other.match(full) != []


def test_one_changed_token_gives_no_hit() -> None:
    trie = PrefixTrie(1 << 30)
    chunk = _tokens(10, CHUNK)
    trie.insert(None, tuple(chunk), _kv(CHUNK), None, 0)

    changed = list(chunk)
    changed[CHUNK - 1] += 1
    assert trie.match(changed) == []
    assert trie.match(chunk) != []


def test_disabled_trie_returns_nothing_and_stores_nothing() -> None:
    trie = PrefixTrie(1 << 30, enabled=False)
    node = trie.insert(None, tuple(_tokens(0, CHUNK)), _kv(CHUNK), None, 0)

    assert trie.match(_tokens(0, CHUNK)) == []
    assert trie.stats()["nodes"] == 0
    assert trie.stats()["bytes"] == 0
    assert trie._root_children == {}
    assert node.children == {}


def test_pin_blocks_eviction() -> None:
    one_node = _kv(CHUNK).numel() * _kv(CHUNK).element_size()
    trie = PrefixTrie(one_node)

    pinned = trie.insert(None, tuple(_tokens(0, CHUNK)), _kv(CHUNK), None, 0)
    trie.pin([pinned])
    other = trie.insert(None, tuple(_tokens(900, CHUNK)), _kv(CHUNK), None, 1)

    stats = trie.stats()
    assert stats["nodes"] == 1
    assert trie.evictions == 1
    assert trie.match(_tokens(0, CHUNK)) == [pinned]
    assert trie.match(_tokens(900, CHUNK)) == []
    assert other not in trie._nodes


def test_a_node_with_children_is_never_evicted() -> None:
    one_node = _kv(CHUNK).numel() * _kv(CHUNK).element_size()
    trie = PrefixTrie(2 * one_node)

    first = trie.insert(None, tuple(_tokens(0, CHUNK)), _kv(CHUNK), None, 0)
    child = trie.insert(first, tuple(_tokens(CHUNK, CHUNK)), _kv(CHUNK), None, 0)
    trie.pin([child])

    # A third root node exceeds the budget; the parent's child blocks the
    # parent, the child is pinned, so the new unpinned leaf is the victim.
    trie.insert(None, tuple(_tokens(900, CHUNK)), _kv(CHUNK), None, 5)

    assert first in trie._nodes
    assert child in trie._nodes
    assert trie.evictions == 1
    assert trie.stats()["nodes"] == 2
    assert trie.match(_tokens(0, 2 * CHUNK)) == [first, child]


def test_lru_evicts_the_older_leaf() -> None:
    one_node = _kv(CHUNK).numel() * _kv(CHUNK).element_size()
    trie = PrefixTrie(one_node)

    older = trie.insert(None, tuple(_tokens(0, CHUNK)), _kv(CHUNK), None, 1)
    newer = trie.insert(None, tuple(_tokens(900, CHUNK)), _kv(CHUNK), None, 5)

    assert older not in trie._nodes
    assert newer in trie._nodes
    assert trie.evictions == 1
    assert trie.match(_tokens(0, CHUNK)) == []
    assert trie.match(_tokens(900, CHUNK)) == [newer]


def test_a_fresh_trie_has_zero_nodes() -> None:
    trie = PrefixTrie(1 << 30)
    assert trie.stats() == {"nodes": 0, "bytes": 0, "peak": 0}
    assert trie.evictions == 0
    assert trie.match(_tokens(0, 10)) == []


def test_stats_counts_nodes_bytes_and_peak() -> None:
    trie = PrefixTrie(1 << 30)
    first_kv = _kv(CHUNK, 1.0)
    second_kv = _kv(40, 2.0)
    trie.insert(None, tuple(_tokens(0, CHUNK)), first_kv, None, 0)
    node = trie.match(_tokens(0, CHUNK))[0]
    trie.insert(node, tuple(_tokens(CHUNK, 40)), second_kv, None, 0)

    first_bytes = first_kv.numel() * first_kv.element_size()
    second_bytes = second_kv.numel() * second_kv.element_size()
    stats = trie.stats()
    assert stats["nodes"] == 2
    assert stats["bytes"] == first_bytes + second_bytes
    assert stats["peak"] == first_bytes + second_bytes
