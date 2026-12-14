# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""Cloud-side Engram inputs of DeepSeek V4.1 under LWD.

The cloud holds no prompt token ids, so per step it hands the native Engram
hash (the V4.1 model's ``prepare_engram_inputs``) what the edge sent instead:

* ``external_hashes`` / ``external_rows``: the edge's bucket indices of this
  step's prompt rows (UP payload), replacing the native hashes of those rows;
* the lookback window: for decode steps whose n-gram still reaches the
  prompt, the ids of the prompt tail, looked back up from the embeddings the
  tail rows carry on the UP payload (``LwdEmbedLookup``). Both the lookup and
  its answer stay on the device, in a per-request cell tensor: a host sync on
  this worker waits for however far the host has already run ahead, which is
  up to a whole prefill forward, and a prompt id may not reach the host at all;
* the model ``input_ids``: real ids on decode rows, 0 on prompt rows except
  the public image placeholder ids that MoE ``bias_vl`` and the Engram dead
  mask read.

The lookback window is built on device from the device positions: under async
speculative decoding the CPU computed-token counts run ahead by the drafts
assumed accepted, while the hash kernel locates window cells from the device
chunk start.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, NamedTuple

import numpy as np
import torch
from vllm.lwd_logger import lwd_logger

from vllm_ascend.ops.fused_moe.router.fused_topk_router import DEEPSEEK_V4_IMAGE_SENTINEL_COUNT
from vllm_ascend.worker.lwd_cloud_model.lwd_embed_lookup import LWD_NO_EMBED_ROW, LwdEmbedLookup
from vllm_ascend.worker.lwd_hash.lwd_up_payload import lwd_engram_payload_dims

if TYPE_CHECKING:
    from torch import nn
    from vllm.config import ModelConfig
    from vllm.v1.worker.gpu_input_batch import CachedRequestState

LwdStageToDevice = Callable[[np.ndarray, int], torch.Tensor]
"""``LwdPinnedStaging.stage_to_device``: stage a host array, return its device view."""

_LWD_HASHED_ROW = -1
"""Row code of rows the cloud hashes itself: decode, draft and padding rows."""
_LWD_PROMPT_ID = 0
"""Information-free model input id of prompt rows."""
_LWD_NO_WINDOW_CELL = -1
"""Window cell that is not a prompt cell, as in the native lookback window."""
_LWD_SPAN_FIELDS = 3
"""An image placeholder span is (start, length, token_id)."""


@dataclass(frozen=True)
class LwdEngramDims:
    """Engram dimensions of the cloud model, read from its config."""

    num_layers: int
    num_hash_cols: int
    max_ngram_size: int
    image_token_id: int
    """First of the image placeholder ids that MoE ``bias_vl`` routes as image."""
    image_pad_token_id: int
    """Second image id of the Engram dead mask, read as ``prepare_engram`` does."""

    @property
    def lookback_depth(self) -> int:
        return self.max_ngram_size - 1

    @classmethod
    def from_model_config(cls, model_config: ModelConfig) -> LwdEngramDims | None:
        """None for a model without Engram layers."""
        text_config = model_config.hf_text_config
        num_layers, num_hash_cols = lwd_engram_payload_dims(text_config)
        if not num_layers:
            return None
        hf_config = model_config.hf_config
        image_token_id = hf_config.image_token_id
        return cls(
            num_layers,
            num_hash_cols,
            text_config.engram_max_ngram_size,
            image_token_id,
            getattr(hf_config, "image_pad_token_id", image_token_id + 1),
        )

    def is_image_id(self, token_ids: np.ndarray) -> np.ndarray:
        return (token_ids >= self.image_token_id) & (token_ids < self.image_token_id + DEEPSEEK_V4_IMAGE_SENTINEL_COUNT)


class LwdEngramBatchView(NamedTuple):
    """Request state per input-batch row of one step."""

    req_ids: Sequence[str]
    num_computed_tokens: np.ndarray
    num_prompt_tokens: np.ndarray


@dataclass
class _LwdEngramRecord:
    image_spans: np.ndarray
    """int64 [num_spans, 3], from the request's first received chunk."""
    tail_cells: torch.Tensor
    """Device int64 [lookback_depth] window values of prompt positions ``P - 1 - t``.

    A view into the step buffer's slot of this request, so the window can gather
    it without a copy per step. The ids are prompt ids: they may not leave the
    device, and neither may the lookup that produces them.
    """
    tail_filled: np.ndarray
    """bool [lookback_depth], True once the cell holds its final value.

    A tail position is filled by the chunk that carries its embedding, which
    is not always the last one: a chunk boundary can split the tail. Cells of
    positions before the prompt start, and of image placeholder positions, need
    no chunk and start out filled.
    """
    tail_embeds: torch.Tensor | None = None
    """Device [lookback_depth, hidden] rows looked up for this request's slots.

    A slot that carries no prompt row of its own holds a table row instead, so
    the batched lookup resolves every slot and the misses it reports are the
    real ones.
    """
    slot: int = 0
    """Row of the step buffer holding ``tail_cells``."""

    @property
    def tail_complete(self) -> bool:
        return bool(self.tail_filled.all())


def lwd_embed_lookup(model: nn.Module) -> LwdEmbedLookup:
    """Reverse lookup of the model's own token embedding table.

    The table is taken by name, not by type: the LM head and the Engram tables
    are vocabulary embeddings too, and only this one is what the edge embedded
    the prompt with.

    Raises:
        ValueError: The model has no token embedding table.
    """
    # Imported here: the module pulls in the vocabulary embedding layer, whose
    # import chain only a loaded model needs.
    from vllm.model_executor.layers.vocab_parallel_embedding import VocabParallelEmbedding

    embedding = next(
        (
            module
            for name, module in model.named_modules()
            if name.endswith("embed_tokens") and isinstance(module, VocabParallelEmbedding)
        ),
        None,
    )
    if embedding is None:
        raise ValueError("[LWD] the cloud model has Engram layers but no token embedding table")
    return LwdEmbedLookup(
        embedding.weight,
        embedding.shard_indices.org_vocab_start_index,
        embedding.org_vocab_size,
    )


def lwd_check_image_placeholder_spans(req_id: str, spans: Sequence[int], has_engram: bool) -> None:
    """Reject spans a cloud model without Engram layers cannot route.

    Their geometry is checked against the prompt in ``_image_spans``.

    Raises:
        ValueError: A model without Engram layers received spans.
    """
    if spans and not has_engram:
        raise ValueError(f"[LWD] received Engram records for a cloud model without Engram layers (req={req_id})")


class LwdEngramInputs:
    """Per-request Engram records and the per-step device inputs built from them.

    Device buffers are persistent so graph capture and replay see the same
    addresses. Per-step state is valid from ``plan_step`` to ``end_step``.
    """

    def __init__(
        self,
        dims: LwdEngramDims,
        device: torch.device,
        embed_lookup: LwdEmbedLookup,
        max_num_tokens: int,
        max_num_reqs: int,
        num_spec_tokens: int,
    ) -> None:
        """Allocate the step buffers.

        Args:
            dims: Engram dimensions of the cloud model.
            device: Device of the model, holding the step buffers.
            embed_lookup: Reverse lookup of the cloud's embedding table, which
                recovers the ids of the prompt tail.
            max_num_tokens: Row capacity of one step.
            max_num_reqs: Request capacity of one step.
            num_spec_tokens: Draft tokens per request and step.
        """
        self.dims = dims
        # The real chunk start trails the CPU count by at most the drafts, so
        # the tail can be needed while the CPU count is below this reach.
        self._tail_reach = dims.lookback_depth + num_spec_tokens
        self._embed_lookup = embed_lookup
        self._records: dict[str, _LwdEngramRecord] = {}
        self._hashes = torch.zeros(
            max_num_tokens, dims.num_layers, dims.num_hash_cols, dtype=torch.int32, device=device
        )
        self._rows = torch.zeros(max_num_tokens, dtype=torch.bool, device=device)
        self._input_ids = torch.zeros(max_num_tokens, dtype=torch.int32, device=device)
        self._cols = torch.arange(dims.lookback_depth, device=device)
        # One cell row per request, held on the device so a request's ids never
        # leave it. A step gathers its requests' rows by slot number.
        self._cell_slots = torch.full(
            (max_num_reqs, dims.lookback_depth), _LWD_NO_WINDOW_CELL, dtype=torch.int64, device=device
        )
        self._free_slots = list(range(max_num_reqs - 1, -1, -1))
        # Misses of the last resolution, counted on the device and read back one
        # resolution later: a readback on the step that produced it would wait
        # for the host to catch up with the device, which is the cost this path
        # exists to avoid. The readback is a device-to-host copy, so it needs
        # page-locked storage to be asynchronous (trivially pinned on a CPU).
        self._tail_miss_pinned = device.type != "cpu"
        self._tail_miss_report: tuple[torch.Tensor, str, int, int] | None = None
        self.row_codes_capacity = max_num_tokens
        self.window_capacity = 2 * max_num_reqs
        self._step_injected: set[int] = set()
        self._step_tokens: int | None = None
        self._step_row_codes: torch.Tensor | None = None

    def add_prompt_chunk(
        self,
        req_id: str,
        start: int,
        prompt_len: int,
        spans: list[int],
        embeds: torch.Tensor,
    ) -> None:
        """Create the record on the first received chunk and fill the prompt tail.

        The first received chunk can start after zero when prefix caching covers
        the prompt prefix. The full-request spans are supplied on every call and
        are read only when creating the record. The tail is the last
        ``lookback_depth`` prompt positions, so the chunks that carry them stage
        their rows and resolve their ids here: at this point the host is at most
        one step's copies behind the device, while in the look-back step it
        would already be a whole prefill forward ahead.

        Args:
            req_id: The request this chunk belongs to.
            start: Prompt offset of the chunk.
            prompt_len: Prompt tokens of the request.
            spans: Flattened image placeholder spans of the request.
            embeds: ``[chunk tokens, hidden]`` UP embeddings of this chunk, on
                device; both the staging and the lookup stay there.

        Raises:
            ValueError: The spans are malformed or fall outside the prompt, or
                the request count exceeds the record capacity.
        """
        record = self._records.get(req_id)
        if record is None:
            record = self._new_record(req_id, prompt_len, spans)
            self._records[req_id] = record
        self._resolve_tail(req_id, record, prompt_len, self._stage_tail(record, start, prompt_len, embeds))

    def _new_record(self, req_id: str, prompt_len: int, spans: list[int]) -> _LwdEngramRecord:
        """A record with its image spans, its cell slot and an empty tail.

        Image positions take ``image_token_id`` straight away: the native dead
        mask reads it as a pad, and their embedding is a vision tower output
        that is in no table to look up. Positions before the prompt start keep
        ``_LWD_NO_WINDOW_CELL``, as in the native window. Both are written with
        scalar fills of the slot, so the cells never pass through the host.
        """
        if not self._free_slots:
            raise ValueError(f"[LWD] Engram records of {req_id} exceed the {self._cell_slots.shape[0]} slots")
        slot = self._free_slots.pop()
        depth = self.dims.lookback_depth
        image_spans = self._image_spans(req_id, prompt_len, spans)
        positions = prompt_len - 1 - np.arange(depth)
        image = (positions >= 0) & self._spans_cover(image_spans, positions)
        cells = self._cell_slots[slot]
        cells.fill_(_LWD_NO_WINDOW_CELL)
        for index in np.flatnonzero(image).tolist():
            cells[index] = self.dims.image_token_id
        settled = image | (positions < 0)
        return _LwdEngramRecord(
            image_spans=image_spans,
            tail_cells=cells,
            tail_filled=settled,
            slot=slot,
        )

    def _stage_tail(
        self,
        record: _LwdEngramRecord,
        start: int,
        prompt_len: int,
        embeds: torch.Tensor,
    ) -> np.ndarray:
        """Copy the tail rows this chunk carries into the record's row buffer.

        Returns:
            bool [lookback_depth]: the slots this chunk filled.

        Rows are copied one at a time with Python-int coordinates: a device
        index tensor would be a synchronous H2D, which parks the host behind
        this step's prompt-window copy, broadcast and device copy, and reports
        their whole latency here.
        """
        depth = self.dims.lookback_depth
        positions = prompt_len - 1 - np.arange(depth)
        mine = ~record.tail_filled & (positions >= start) & (positions < start + embeds.shape[0])
        if not mine.any():
            return mine
        if record.tail_embeds is None:
            # Every slot holds a table row, so a slot this chunk does not carry
            # still resolves and cannot be counted as a missing row.
            record.tail_embeds = self._embed_lookup.filler_row.repeat(depth, 1)
        for slot, offset in zip(np.flatnonzero(mine).tolist(), (positions[mine] - start).tolist()):
            record.tail_embeds[slot].copy_(embeds[offset])
        return mine

    def _resolve_tail(
        self,
        req_id: str,
        record: _LwdEngramRecord,
        prompt_len: int,
        mine: np.ndarray,
    ) -> None:
        """Recover the ids of the tail rows this chunk carried.

        The lookup and the write into the cells are both device work, issued in
        order on the step's stream, so nothing here waits for the device: the
        cells are final once this returns, as far as the window that reads them
        on the same stream is concerned. A row matching no table row is
        counted, and reported at the next resolution, where its readback needs
        no sync; the cell it leaves behind is an empty window cell, so one bad
        lookup does not take down the service.
        """
        self._report_tail_misses()
        if not mine.any():
            return
        ids = self._embed_lookup.lookup(record.tail_embeds)
        for slot in np.flatnonzero(mine).tolist():
            record.tail_cells[slot] = ids[slot]
        record.tail_filled[mine] = True
        misses = (ids == LWD_NO_EMBED_ROW).sum()
        readback = torch.empty(1, dtype=torch.int64, pin_memory=self._tail_miss_pinned)
        readback.copy_(misses, non_blocking=True)
        self._tail_miss_report = (readback, req_id, prompt_len, int(mine.sum()))
        lwd_logger.info(
            "[LWD] Engram tail resolved req=%s rows=%d complete=%s",
            req_id,
            int(mine.sum()),
            record.tail_complete,
        )

    def _report_tail_misses(self) -> None:
        """Log the misses of the previous resolution, from its own readback."""
        report = self._tail_miss_report
        if report is None:
            return
        self._tail_miss_report = None
        readback, req_id, prompt_len, rows = report
        misses = int(readback[0])
        if not misses:
            return
        lwd_logger.error(
            "[LWD] Engram tail of %s: %d of the %d prompt rows resolved to no row of the cloud's "
            "embedding table: the edge and the cloud serve different weights, or the rows arrived "
            "corrupted (missing_rows=%d prompt_len=%d)",
            req_id,
            misses,
            rows,
            misses,
            prompt_len,
        )

    def _image_spans(self, req_id: str, prompt_len: int, spans: list[int]) -> np.ndarray:
        """Validated int64 ``[num_spans, 3]`` of ``(start, length, token_id)``.

        Raises:
            ValueError: The spans are malformed or fall outside the prompt.
        """
        if len(spans) % _LWD_SPAN_FIELDS:
            raise ValueError(f"[LWD] image placeholder spans of {req_id} are not (start, length, id) triples")
        image_spans = np.asarray(spans, dtype=np.int64).reshape(-1, _LWD_SPAN_FIELDS)
        starts, lengths, token_ids = image_spans.T
        if ((starts < 0) | (lengths <= 0) | (starts + lengths > prompt_len) | ~self.dims.is_image_id(token_ids)).any():
            raise ValueError(
                f"[LWD] image placeholder spans of {req_id} must lie inside its {prompt_len}-token prompt "
                "and carry image placeholder ids"
            )
        return image_spans

    @staticmethod
    def _spans_cover(image_spans: np.ndarray, positions: np.ndarray) -> np.ndarray:
        """Which ``positions`` fall in an image placeholder span."""
        if not image_spans.size:
            return np.zeros(positions.size, dtype=bool)
        starts, lengths = image_spans[:, 0, None], image_spans[:, 1, None]
        return ((positions >= starts) & (positions < starts + lengths)).any(axis=0)

    def write_prompt_hashes(self, batch_index: int, out: int, hashes: torch.Tensor) -> None:
        """Copy one request's UP bucket indices to its rows starting at ``out``."""
        count = hashes.shape[0]
        if out + count > self._hashes.shape[0]:
            raise ValueError(f"[LWD] Engram prompt rows [{out}, {out + count}) exceed the step capacity")
        self._hashes[out : out + count].copy_(hashes)
        self._step_injected.add(batch_index)

    def plan_step(
        self,
        batch: LwdEngramBatchView,
        num_scheduled_tokens: np.ndarray,
        stage: LwdStageToDevice,
    ) -> None:
        """Check this step's prompt rows and stage their row codes.

        A row code is the model input id of a prompt row, or ``_LWD_HASHED_ROW``.

        Raises:
            ValueError: A request mixes prompt and generated rows in one step,
                or its prompt rows have no UP hashes or no Engram record.
        """
        counts = num_scheduled_tokens[: len(batch.req_ids)]
        total = int(counts.sum())
        codes: np.ndarray | None = None
        row = 0
        for index, req_id in enumerate(batch.req_ids):
            count = int(counts[index])
            start = int(batch.num_computed_tokens[index])
            prompt_len = int(batch.num_prompt_tokens[index])
            if count and start < prompt_len:
                if codes is None:
                    codes = np.full(total, _LWD_HASHED_ROW, dtype=np.int32)
                self._plan_prompt_rows(req_id, index, start, prompt_len, codes[row : row + count])
            row += count
        self._step_injected.clear()
        self._step_tokens = total
        self._step_row_codes = None if codes is None else stage(codes, total)

    def _plan_prompt_rows(
        self,
        req_id: str,
        batch_index: int,
        start: int,
        prompt_len: int,
        codes: np.ndarray,
    ) -> None:
        end = start + codes.size
        if end > prompt_len:
            # Prompt rows take the edge's hashes and generated rows the native
            # ones; one chunk of both cannot occur, since a prefill chunk is
            # sampled before any generated position exists.
            raise ValueError(
                f"[LWD] rows [{start}, {end}) of {req_id} cross its prompt length {prompt_len} in one step"
            )
        if batch_index not in self._step_injected:
            raise ValueError(f"[LWD] prompt rows [{start}, {end}) of {req_id} have no UP Engram hashes")
        record = self._records.get(req_id)
        if record is None:
            raise ValueError(f"[LWD] {req_id} has no Engram record from its first prompt chunk")
        codes[:] = _LWD_PROMPT_ID
        for span_start, span_len, token_id in record.image_spans:
            lo, hi = max(int(span_start), start), min(int(span_start + span_len), end)
            if lo < hi:
                codes[lo - start : hi - start] = token_id

    def build_window(
        self,
        window: torch.Tensor,
        batch: LwdEngramBatchView,
        positions: torch.Tensor,
        query_start_loc: torch.Tensor,
        stage: LwdStageToDevice,
    ) -> torch.Tensor:
        """Fill the lookback window for this step.

        Window column ``c`` of a request is position ``S - 1 - c`` (``S`` its
        device chunk start), as natively. Once the request is past its prompt
        (``S >= P``), the cell of prompt position ``P - 1 - t`` takes tail
        entry ``t`` of its record. All other cells are -1: generated positions
        come from the slot cache as natively, and the rows of a prefill chunk
        take the edge's hashes.

        Returns:
            ``window``, int32 ``[max_num_reqs, lookback_depth]``.
        """
        depth = self.dims.lookback_depth
        if window.shape[1] != depth:
            raise ValueError(f"[LWD] lookback window depth {window.shape[1]} != Engram lookback depth {depth}")
        window.fill_(_LWD_NO_WINDOW_CELL)
        index = self._window_index(batch)
        if index is None:
            return window
        num_reqs = len(batch.req_ids)
        staged = stage(index, index.size)
        prompt_lens = staged[:num_reqs].unsqueeze(1)
        # The cells themselves stay in their record's device slot: only the slot
        # numbers travel, so no prompt id passes through the host.
        cells = self._cell_slots[staged[num_reqs:]]
        first_rows = query_start_loc[:num_reqs].long().clamp_(max=positions.shape[0] - 1)
        starts = positions[first_rows].unsqueeze(1)
        tail_index = self._cols + prompt_lens - starts
        # S >= P bounds t by the column; entries before the prompt start are
        # already -1 in the record.
        live = (starts >= prompt_lens) & (tail_index >= 0)
        tail_index.clamp_(0, depth - 1)
        window[:num_reqs] = torch.where(live, cells.gather(1, tail_index), _LWD_NO_WINDOW_CELL)
        # Where the edge's tail ids actually land. The ids can travel intact
        # and still be read at the wrong column if `tail_index` is off, which
        # no other log would show; only requests on their tail are listed. The
        # listing is a device readback, so it waits for the whole step's queue
        # and costs that wait: debug only, one line per request on its tail.
        if lwd_logger.isEnabledFor(logging.DEBUG):
            for index_in_batch in live.any(dim=1).nonzero().flatten().tolist():
                lwd_logger.debug(
                    "[engram] cloud window req=%s start=%d prompt=%d tail_index=%s cells=%s",
                    batch.req_ids[index_in_batch],
                    int(starts[index_in_batch, 0]),
                    int(prompt_lens[index_in_batch, 0]),
                    tail_index[index_in_batch].tolist(),
                    window[index_in_batch].tolist(),
                )
        return window

    def _window_index(self, batch: LwdEngramBatchView) -> np.ndarray | None:
        """int64 ``[P (R) | cell slots (R)]``, or None when no request can reach its tail.

        None when no request is close enough to its prompt tail for a cell to
        come from it; every cell is then -1.
        """
        computed = batch.num_computed_tokens
        prompt_lens = batch.num_prompt_tokens
        reachable = (computed >= prompt_lens) & (computed < prompt_lens + self._tail_reach)
        if not reachable.any():
            return None
        num_reqs = len(batch.req_ids)
        host = np.zeros(2 * num_reqs, dtype=np.int64)
        host[:num_reqs] = prompt_lens
        slots = host[num_reqs:]
        for index in np.flatnonzero(reachable):
            req_id = batch.req_ids[index]
            record = self._records.get(req_id)
            if record is None:
                raise ValueError(f"[LWD] {req_id} reaches its prompt tail without an Engram record")
            if not record.tail_complete:
                raise ValueError(
                    f"[LWD] {req_id} reaches its prompt tail with "
                    f"{int((~record.tail_filled).sum())} cell(s) still unfilled"
                )
            slots[index] = record.slot
        return host

    def model_input_ids(self, input_ids: torch.Tensor, num_tokens_padded: int) -> torch.Tensor:
        """This step's model input ids in the persistent buffer.

        Decode and draft rows keep their real ids from ``input_ids``, prompt
        rows take their row code; padding rows and synthetic forwards (dummy,
        profile, capture) are 0. Also fills the external-row mask.
        """
        ids = self._input_ids[:num_tokens_padded]
        rows = self._rows[:num_tokens_padded]
        ids.zero_()
        rows.zero_()
        total = self._step_tokens
        if total is None:
            return ids
        if total > num_tokens_padded:
            raise ValueError(f"[LWD] {total} scheduled Engram rows exceed the {num_tokens_padded} model input rows")
        real_ids = input_ids[:total].clamp(min=0)
        codes = self._step_row_codes
        if codes is None:
            ids[:total] = real_ids
        else:
            ids[:total] = torch.where(codes >= 0, codes, real_ids)
            rows[:total] = codes >= 0
        return ids

    def device_inputs(self) -> dict[str, torch.Tensor]:
        """Extra ``prepare_engram_inputs`` kwargs of this step; empty without prompt rows."""
        if self._step_row_codes is None:
            return {}
        return {"external_hashes": self._hashes, "external_rows": self._rows}

    def end_step(self) -> None:
        self._step_injected.clear()
        self._step_tokens = None
        self._step_row_codes = None

    def release(self, req_id: str) -> None:
        """Drop one record and hand its cell slot back to the next request."""
        record = self._records.pop(req_id, None)
        if record is not None:
            self._free_slots.append(record.slot)

    def release_consumed(self, requests: Mapping[str, CachedRequestState]) -> None:
        """Drop the records of requests this batch no longer holds.

        Kept while the request is in the batch, rather than dropped once its
        computed tokens pass the tail: rejected draft tokens roll
        ``num_computed_tokens`` back (``Scheduler.update_from_output``), so a
        request can re-enter its look-back window after leaving it, and the
        drop is not reversible. ``lwd_release_finished`` releases the rest on
        the engine's signal, which also covers a prefill aborted mid-way.
        """
        for req_id in list(self._records):
            if req_id not in requests:
                self.release(req_id)
