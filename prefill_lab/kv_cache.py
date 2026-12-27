"""First-principles Paged KV-Cache block manager with Automatic Prefix Caching (APC).

Directly addresses the Week 2 L4 profiler finding where HuggingFace DynamicCache
invoked `aten::cat` 2,320 times and churned 1.03 GB of CUDA allocations in 16 steps.

Design:
- Physical KV memory is split into `num_blocks` fixed-size blocks (`block_size` tokens each).
- Each sequence holds a logical -> physical `block_table: list[int]`.
- Full blocks (length == block_size) are content-hashed chained to their parent block
  hash (prefix-chain hashing, same principle as vLLM APC).
- When a new request arrives with an identical prefix (e.g., SHARED_SYSTEM_PROMPT),
  matching full blocks are reused immediately (`ref_count += 1`), skipping prefill
  compute for those prefix tokens.
- Unreferenced cached blocks (`ref_count == 0`) remain in an LRU eviction queue until
  memory pressure forces reuse.
"""

from __future__ import annotations

import hashlib
from collections import OrderedDict
from dataclasses import dataclass, field


@dataclass
class PhysicalBlock:
    block_id: int
    ref_count: int = 0
    prefix_hash: str | None = None
    num_filled: int = 0


@dataclass
class BlockAllocationResult:
    block_table: list[int]
    cached_prefix_tokens: int
    newly_allocated_blocks: int
    evicted_blocks: int


@dataclass
class KVPoolStats:
    total_blocks: int
    block_size: int
    free_blocks: int
    active_blocks: int
    cached_evictable_blocks: int
    prefix_hits: int
    prefix_misses: int
    evictions: int
    peak_used_blocks: int

    @property
    def utilization(self) -> float:
        used = self.total_blocks - self.free_blocks - self.cached_evictable_blocks
        return round(used / self.total_blocks, 4) if self.total_blocks > 0 else 0.0


def compute_block_hash(parent_hash: str | None, token_ids: tuple[int, ...]) -> str:
    """Prefix-chained SHA-256 hash for a full KV block."""
    h = hashlib.sha256()
    if parent_hash is not None:
        h.update(parent_hash.encode("ascii"))
    h.update(b":")
    h.update(",".join(str(t) for t in token_ids).encode("ascii"))
    return h.hexdigest()[:16]


class PagedKVBlockManager:
    """Virtual-memory-style KV block allocator with prefix sharing & LRU eviction."""

    def __init__(
        self,
        num_blocks: int,
        block_size: int = 16,
        enable_prefix_caching: bool = True,
    ) -> None:
        if num_blocks <= 0:
            raise ValueError("num_blocks must be > 0")
        if block_size <= 0:
            raise ValueError("block_size must be > 0")

        self.num_blocks = num_blocks
        self.block_size = block_size
        self.enable_prefix_caching = enable_prefix_caching

        self.blocks: list[PhysicalBlock] = [PhysicalBlock(i) for i in range(num_blocks)]
        # Never-used or freed uncached blocks (O(1) pop/push)
        self._free_ids: list[int] = list(reversed(range(num_blocks)))
        # prefix_hash -> block_id (only blocks currently valid in cache)
        self._hash_to_block: dict[str, int] = {}
        # LRU of cached blocks with ref_count == 0 (evictable under memory pressure)
        self._evictable_lru: OrderedDict[int, str] = OrderedDict()

        self.prefix_hits = 0
        self.prefix_misses = 0
        self.evictions = 0
        self.peak_used_blocks = 0

    @property
    def available_blocks(self) -> int:
        """Blocks immediately allocatable (free + evictable cached blocks)."""
        return len(self._free_ids) + len(self._evictable_lru)

    def _update_peak(self) -> None:
        active = self.num_blocks - len(self._free_ids) - len(self._evictable_lru)
        self.peak_used_blocks = max(self.peak_used_blocks, active)

    def _allocate_one_fresh_block(self) -> tuple[int, bool]:
        """Return (block_id, was_evicted). Caller must check `available_blocks >= 1`."""
        if self._free_ids:
            bid = self._free_ids.pop()
            blk = self.blocks[bid]
            blk.ref_count = 1
            blk.prefix_hash = None
            blk.num_filled = 0
            self._update_peak()
            return bid, False

        if self._evictable_lru:
            bid, old_hash = self._evictable_lru.popitem(last=False)  # oldest LRU
            self._hash_to_block.pop(old_hash, None)
            blk = self.blocks[bid]
            blk.ref_count = 1
            blk.prefix_hash = None
            blk.num_filled = 0
            self.evictions += 1
            self._update_peak()
            return bid, True

        raise MemoryError("KV block pool exhausted: no free or evictable blocks available")

    def match_prefix(self, token_ids: list[int]) -> tuple[list[int], list[str | None]]:
        """Find longest contiguous chain of cached full blocks for `token_ids`.

        Leaves at least 1 token uncached if the entire prompt hits cache, because
        attention still needs at least 1 query token to produce the first logits.
        """
        num_full_blocks = len(token_ids) // self.block_size
        # Keep at least 1 prompt token to compute logits on if prompt is an exact multiple.
        if num_full_blocks * self.block_size == len(token_ids) and num_full_blocks > 0:
            num_full_blocks -= 1

        block_hashes: list[str | None] = []
        matched_ids: list[int] = []
        parent_hash: str | None = None
        still_matching = self.enable_prefix_caching

        for b_idx in range(num_full_blocks):
            chunk = tuple(token_ids[b_idx * self.block_size : (b_idx + 1) * self.block_size])
            b_hash = compute_block_hash(parent_hash, chunk)
            block_hashes.append(b_hash)
            parent_hash = b_hash

            if still_matching and b_hash in self._hash_to_block:
                matched_ids.append(self._hash_to_block[b_hash])
            else:
                still_matching = False

        return matched_ids, block_hashes

    def can_allocate_prompt(self, token_ids: list[int]) -> bool:
        """Check whether enough blocks exist (after prefix hits + evictions) for prompt."""
        total_blocks_needed = (len(token_ids) + self.block_size - 1) // self.block_size
        matched_ids, _ = self.match_prefix(token_ids)
        # Matched blocks that are currently evictable would be pinned (removed from evictable pool).
        evictable_hits = sum(1 for bid in matched_ids if bid in self._evictable_lru)
        new_blocks_needed = total_blocks_needed - len(matched_ids)
        return (self.available_blocks - evictable_hits) >= new_blocks_needed

    def allocate_prompt(self, token_ids: list[int]) -> BlockAllocationResult:
        """Allocate logical block table for a prompt, reusing cached prefix blocks."""
        total_blocks_needed = max(1, (len(token_ids) + self.block_size - 1) // self.block_size)
        matched_ids, full_hashes = self.match_prefix(token_ids)

        evictable_hits = sum(1 for bid in matched_ids if bid in self._evictable_lru)
        new_blocks_needed = total_blocks_needed - len(matched_ids)
        if (self.available_blocks - evictable_hits) < new_blocks_needed:
            raise MemoryError(
                f"Cannot allocate {new_blocks_needed} blocks (available={self.available_blocks})"
            )

        block_table: list[int] = []
        for bid in matched_ids:
            blk = self.blocks[bid]
            if blk.ref_count == 0:
                self._evictable_lru.pop(bid, None)
            blk.ref_count += 1
            block_table.append(bid)
            self.prefix_hits += 1

        if full_hashes and len(matched_ids) < len(full_hashes):
            self.prefix_misses += len(full_hashes) - len(matched_ids)

        evicted = 0
        for logical_idx in range(len(matched_ids), total_blocks_needed):
            bid, was_evicted = self._allocate_one_fresh_block()
            if was_evicted:
                evicted += 1
            blk = self.blocks[bid]
            blk.num_filled = 0
            block_table.append(bid)

        self._update_peak()
        return BlockAllocationResult(
            block_table=block_table,
            cached_prefix_tokens=len(matched_ids) * self.block_size,
            newly_allocated_blocks=new_blocks_needed,
            evicted_blocks=evicted,
        )

    def mark_tokens_computed(
        self,
        block_table: list[int],
        token_ids: list[int],
        num_computed_tokens: int,
    ) -> None:
        """Update filled counts and publish newly completed full blocks into prefix cache.

        Only blocks whose K,V tensors have actually been written to the KV pool become
        visible to future prefix lookups — preventing chunked-prefill cache races.
        """
        full_computed_blocks = min(len(block_table), num_computed_tokens // self.block_size)
        # Update partial tail block fill count if present.
        rem = num_computed_tokens % self.block_size
        if rem > 0 and full_computed_blocks < len(block_table):
            self.blocks[block_table[full_computed_blocks]].num_filled = rem

        parent_hash: str | None = None
        for b_idx in range(full_computed_blocks):
            bid = block_table[b_idx]
            blk = self.blocks[bid]
            blk.num_filled = self.block_size
            if not self.enable_prefix_caching:
                continue
            start = b_idx * self.block_size
            end = start + self.block_size
            if end > len(token_ids):
                break
            b_hash = compute_block_hash(parent_hash, tuple(token_ids[start:end]))
            parent_hash = b_hash
            if blk.prefix_hash is None and b_hash not in self._hash_to_block:
                blk.prefix_hash = b_hash
                self._hash_to_block[b_hash] = bid

    def can_append_token(self, current_seq_len: int) -> bool:
        """True if appending 1 more token fits in last block or a free/evictable block exists."""
        if current_seq_len % self.block_size != 0:
            return True
        return self.available_blocks >= 1

    def append_token_slot(self, block_table: list[int], current_seq_len: int) -> tuple[int, int, bool]:
        """Reserve physical slot for token at 0-based index `current_seq_len`.

        Returns `(physical_block_id, block_offset, allocated_new_block)`.
        """
        offset = current_seq_len % self.block_size
        if offset == 0:
            bid, _evicted = self._allocate_one_fresh_block()
            block_table.append(bid)
            self.blocks[bid].num_filled = 1
            return bid, 0, True

        bid = block_table[-1]
        self.blocks[bid].num_filled = offset + 1
        return bid, offset, False

    def free_sequence(self, block_table: list[int]) -> None:
        """Release all blocks held by a finished, cancelled, or preempted sequence."""
        for bid in block_table:
            blk = self.blocks[bid]
            blk.ref_count = max(0, blk.ref_count - 1)
            if blk.ref_count == 0:
                if self.enable_prefix_caching and blk.prefix_hash is not None:
                    self._evictable_lru[bid] = blk.prefix_hash
                    self._evictable_lru.move_to_end(bid)
                else:
                    blk.num_filled = 0
                    self._free_ids.append(bid)
        block_table.clear()

    def stats(self) -> KVPoolStats:
        active = self.num_blocks - len(self._free_ids) - len(self._evictable_lru)
        return KVPoolStats(
            total_blocks=self.num_blocks,
            block_size=self.block_size,
            free_blocks=len(self._free_ids),
            active_blocks=active,
            cached_evictable_blocks=len(self._evictable_lru),
            prefix_hits=self.prefix_hits,
            prefix_misses=self.prefix_misses,
            evictions=self.evictions,
            peak_used_blocks=self.peak_used_blocks,
        )

    def block_map_snapshot(self) -> list[dict[str, int | str | None]]:
        """Compact per-block state array for the Week 4 live browser KV-cache visualizer."""
        out: list[dict[str, int | str | None]] = []
        for blk in self.blocks:
            if blk.ref_count > 0:
                status = "shared" if blk.ref_count > 1 else "active"
            elif blk.block_id in self._evictable_lru:
                status = "cached"
            else:
                status = "free"
            out.append(
                {
                    "id": blk.block_id,
                    "status": status,
                    "ref": blk.ref_count,
                    "filled": blk.num_filled,
                }
            )
        return out


@dataclass
class TensorPagedKVCache:
    """Pre-allocated PyTorch GPU/CPU tensor pool backing PagedKVBlockManager.

    Layout: `[num_layers, 2, num_blocks, num_kv_heads, block_size, head_dim]`
    Eliminates HuggingFace DynamicCache's per-step `aten::cat` allocations completely.
    """

    num_layers: int
    num_blocks: int
    num_kv_heads: int
    block_size: int
    head_dim: int
    dtype: object
    device: str = "cpu"
    pool: object = field(init=False)

    def __post_init__(self) -> None:
        import torch

        self.pool = torch.empty(
            (self.num_layers, 2, self.num_blocks, self.num_kv_heads, self.block_size, self.head_dim),
            dtype=self.dtype,  # type: ignore[arg-type]
            device=self.device,
        )

    def write_tokens(
        self,
        layer_idx: int,
        block_table: list[int],
        start_pos: int,
        k_new: object,
        v_new: object,
    ) -> None:
        """Scatter new K, V tensors of shape `[num_kv_heads, num_tokens, head_dim]` into blocks."""
        import torch

        k_t: torch.Tensor = k_new  # type: ignore[assignment]
        v_t: torch.Tensor = v_new  # type: ignore[assignment]
        num_tokens = int(k_t.shape[1])
        if num_tokens == 0:
            return

        positions = range(start_pos, start_pos + num_tokens)
        block_ids = [block_table[p // self.block_size] for p in positions]
        slot_offsets = [p % self.block_size for p in positions]

        b_idx = torch.tensor(block_ids, dtype=torch.long, device=k_t.device)
        s_idx = torch.tensor(slot_offsets, dtype=torch.long, device=k_t.device)
        # k_t is [H, T, D]; transpose to [T, H, D] for fused Triton / vectorized scatter
        from prefill_lab.triton_kernels import paged_kv_write

        paged_kv_write(
            k_t.transpose(0, 1),
            v_t.transpose(0, 1),
            self.pool[layer_idx, 0],  # type: ignore[index]
            self.pool[layer_idx, 1],  # type: ignore[index]
            b_idx,
            s_idx,
            use_triton=True,
        )

    def gather_kv(
        self,
        layer_idx: int,
        block_table: list[int],
        seq_len: int,
    ) -> tuple[object, object]:
        """Gather logical contiguous `[1, num_kv_heads, seq_len, head_dim]` K, V view for SDPA.

        Pure-PyTorch Week 3 baseline; Week 5 replaces this gather with a custom Triton kernel.
        """
        import torch

        num_blocks_used = (seq_len + self.block_size - 1) // self.block_size
        used_ids = torch.tensor(
            block_table[:num_blocks_used],
            dtype=torch.long,
            device=self.pool.device,  # type: ignore[attr-defined]
        )
        # [num_blocks_used, H, block_size, D] -> [H, num_blocks_used * block_size, D]
        k_blocks = self.pool[layer_idx, 0, used_ids].permute(1, 0, 2, 3).reshape(  # type: ignore[index]
            self.num_kv_heads, num_blocks_used * self.block_size, self.head_dim
        )
        v_blocks = self.pool[layer_idx, 1, used_ids].permute(1, 0, 2, 3).reshape(  # type: ignore[index]
            self.num_kv_heads, num_blocks_used * self.block_size, self.head_dim
        )
        return (
            k_blocks[:, :seq_len, :].unsqueeze(0),
            v_blocks[:, :seq_len, :].unsqueeze(0),
        )
