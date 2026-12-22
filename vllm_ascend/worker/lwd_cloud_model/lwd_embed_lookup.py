# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""Reverse lookup of a prompt embedding into the raw id that produced it.

The cloud holds no prompt token ids, yet the first decode steps hash n-grams
reaching back into the prompt tail, whose ids the native lookback window
wants. The edge sends those embeddings already: the tail is made of prompt
positions, so it rides the UP payload with every other prompt row.

A row leaves the edge as ``embed_tokens.weight[id]`` and arrives bit-for-bit
(the UP transfer copies, it does not reduce), and both sides serve the same
checkpoint through the same quantization. The row is therefore in the cloud's
own table and the lookup is an exact match, not a nearest neighbour: a row
matching nothing means the two sides disagree on the table, and reporting
that beats hashing a guess.

Comparing against every table row per request would read the whole table, so
rows are digested once at load time and looked up by digest. The digest only
narrows the candidates -- every hit is confirmed bitwise -- so a collision
costs one extra comparison and never a wrong id.

The search runs on the device, and so does its answer. On this worker the host
runs ahead of the device by up to a whole prefill forward, so a search on the
host would first wait that long for the digests of the queried rows and then
again for the answer; and the ids it read out would land on the host, where
prompt ids may not be. Tensor parallelism splits the table over the
vocabulary, so the digest index of every shard is replicated across the ranks
once at load time: each rank then answers for the whole vocabulary alone and
the per-request path enters no collective. Prefill context parallelism shards
the vocabulary over PCP x TP, so the indexes of the TP groups are exchanged
over the PCP group as well.
"""

from __future__ import annotations

import random

import numpy as np
import torch
import torch.distributed as dist
from vllm.lwd_logger import lwd_logger

LWD_NO_EMBED_ROW = -1
"""Id reported for an embedding row no table row matches."""

_LWD_DIGEST_SEED = 0x5DEECE66D
"""Seed of the per-element digest weights; any fixed value will do."""
_LWD_DIGEST_CHUNK = 1024
"""Table rows digested per pass, bounding the peak of the load-time scan."""
_LWD_INT_VIEWS = {1: torch.int8, 2: torch.int16, 4: torch.int32}
"""Integer type of the same width as a float element, to read its bits."""


class LwdEmbedLookup:
    """Raw ids of embedding rows, by digest of the cloud's own embedding table.

    One instance per cloud worker, built once the model has loaded. Tensor
    parallelism, with prefill context parallelism over PCP x TP, splits the
    table over the vocabulary, so each rank owns a shard; the digests of every
    shard are replicated here at load time, which lets a rank answer for rows
    it does not own without a collective.
    """

    def __init__(self, weight: torch.Tensor, vocab_start: int, vocab_size: int) -> None:
        """Digest this rank's shard of the embedding table and publish its index.

        Args:
            weight: This rank's ``[rows, hidden]`` shard of ``embed_tokens``.
            vocab_start: Id of the shard's first row.
            vocab_size: Ids of the whole vocabulary, bounding the shard's own;
                the shard's padding rows past it hold no id and are left out.

        Raises:
            ValueError: The table's elements are of a width with no integer
                view, leaving their bits unreadable.
            RuntimeError: A rank of a group holding table shards withheld its
                digest index, leaving the replicated index incomplete.
        """
        self._weight = weight
        self._hidden_size = weight.shape[1]
        self._vocab_start = vocab_start
        element_size = weight.element_size()
        if element_size not in _LWD_INT_VIEWS:
            raise ValueError(f"[LWD] embedding table of {element_size}-byte elements has no digest")
        self._int_view = _LWD_INT_VIEWS[element_size]
        # Masked to the element's own width: sign extension would spread one
        # element's sign bit over the high bytes of its product, where it
        # would cancel other elements instead of mixing with them.
        self._element_mask = (1 << (8 * element_size)) - 1
        # One odd weight per hidden element; the digest is their wrapping inner
        # product with the row's bits. Odd keeps every element contributing to
        # the low bit, so no element can be silently dropped.
        rng = random.Random(_LWD_DIGEST_SEED)
        self._weights = torch.tensor(
            [rng.getrandbits(63) | 1 for _ in range(self._hidden_size)],
            dtype=torch.int64,
            device=weight.device,
        )
        self._num_local = min(weight.shape[0], max(0, vocab_size - vocab_start))
        self._device_digests, self._device_ids = self._replicated_index()
        lwd_logger.info(
            "[engram] embed lookup: %d local rows from id %d, hidden %d, %d index rows",
            self._num_local,
            vocab_start,
            self._hidden_size,
            self._device_digests.numel(),
        )

    @property
    def filler_row(self) -> torch.Tensor:
        """One ``[hidden]`` row of this rank's shard, for slots nobody reads.

        A batch may hold rows whose answer is not used; every row of such a
        batch still resolves, so the misses it reports are the real ones.
        """
        return self._weight[0]

    def _table_digests(self) -> torch.Tensor:
        """Digest of each of the shard's first ``num_local`` rows."""
        if not self._num_local:
            return torch.zeros(0, dtype=torch.int64, device=self._weight.device)
        return torch.cat(
            [
                self._row_digests(self._weight[start : min(start + _LWD_DIGEST_CHUNK, self._num_local)])
                for start in range(0, self._num_local, _LWD_DIGEST_CHUNK)
            ]
        )

    def _replicated_index(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Device ``(digests, ids)`` of every rank's shard, ordered by digest then id.

        The table is TP-sharded, so one row lives on exactly one rank and an
        index of the local shard alone would miss every row this rank does not
        own. Replicating the digests (not the weights) costs a couple of
        megabytes per rank and is what keeps the per-request search local.

        With the PCP x TP vocabulary sharding one TP group holds only part of
        the vocabulary, so the indexes the TP groups built are exchanged over
        the PCP group next: every rank then holds every shard of the table, as
        it does with tensor parallelism alone.

        Raises:
            RuntimeError: A rank withheld its part of the index.
        """
        local = np.stack(
            [
                self._table_digests().cpu().numpy(),
                np.arange(self._num_local, dtype=np.int64) + self._vocab_start,
            ],
            axis=1,
        )
        from vllm.distributed import get_pcp_group, get_tp_group

        groups = (get_tp_group(), get_pcp_group()) if dist.is_initialized() else ()
        for group in groups:
            if group.world_size == 1:
                continue
            gathered: list[object] = [None] * group.world_size
            dist.all_gather_object(gathered, local, group=group.device_group)
            parts = [part for part in gathered if isinstance(part, np.ndarray)]
            if len(parts) != group.world_size:
                raise RuntimeError(f"[LWD] {len(parts)} of {group.world_size} ranks sent an embedding index")
            local = np.concatenate(parts, axis=0)
        # Ordered by digest, and by ascending id within one digest, so the
        # first match of a row is the lowest matching id: every rank and every
        # run resolve a row bitwise equal to several table rows alike.
        order = np.lexsort((local[:, 1], local[:, 0]))
        return (
            torch.from_numpy(local[order, 0]).to(self._weight.device),
            torch.from_numpy(local[order, 1]).to(self._weight.device),
        )

    def _row_digests(self, rows: torch.Tensor) -> torch.Tensor:
        """Wrapping inner product of each row's bits with the digest weights.

        Elements enter as their raw bit pattern, so rows digest equal exactly
        when they are bitwise equal: the digest reads -0.0 and 0.0 as the
        distinct patterns they are, which is what an exact-match lookup wants.

        Args:
            rows: ``[rows, hidden]`` of the table's dtype.

        Returns:
            int64 ``[rows]``.
        """
        bits = rows.view(self._int_view).to(torch.int64).bitwise_and(self._element_mask)
        return (bits * self._weights).sum(dim=1)

    def lookup(self, embeds: torch.Tensor) -> torch.Tensor:
        """Ids of ``embeds``, ``LWD_NO_EMBED_ROW`` where no table row matches.

        A row equal to several table rows takes the lowest matching id, so
        every rank answers alike for a row its shard holds more than once. The
        search reads and writes the device only: it neither syncs the host,
        which would wait for however far it has run ahead, nor enters a
        collective, which only the rank holding the prompt in host memory could
        join without stalling the others.

        Args:
            embeds: ``[rows, hidden]`` on the table's device, in its dtype.

        Returns:
            int64 ``[rows]`` on the table's device.

        Raises:
            ValueError: The rows are of another width or dtype than the table;
                converting them would change the bits an exact match needs.
        """
        if embeds.shape[1] != self._hidden_size:
            raise ValueError(f"[LWD] embedding rows of width {embeds.shape[1]} != table width {self._hidden_size}")
        if embeds.dtype != self._weight.dtype:
            raise ValueError(
                f"[LWD] embedding rows of dtype {embeds.dtype} != table dtype {self._weight.dtype}; "
                "an exact match reads the bits, which a conversion would change"
            )
        digests = self._row_digests(embeds)
        # One pass over the index: the candidates of every row at once, then
        # the first (lowest-id) hit per row.
        matches = self._device_digests.unsqueeze(0) == digests.unsqueeze(1)
        ids = self._device_ids[matches.to(torch.uint8).argmax(dim=1)]
        return ids.masked_fill_(~matches.any(dim=1), LWD_NO_EMBED_ROW)
