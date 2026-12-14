# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.

import time
from typing import Any

import torch
from vllm.config import VllmConfig
from vllm.config.lwd import LwdConnectionId
from vllm.distributed.parallel_state import get_tp_group
from vllm.v1.worker.gpu.lwd.cloud_input import (
    LwdCloudBatchView,
    LwdCloudInputAssembler,
    LwdPromptStage,
    LwdPromptWindow,
    LwdStagedWindow,
)

from vllm_ascend.worker.lwd_cloud_model.lwd_engram_inputs import (
    LwdEngramInputs,
    lwd_check_image_placeholder_spans,
)
from vllm_ascend.worker.lwd_hash.lwd_hash_routing import (
    LwdHashRoutingState,
    hash_layer_count,
)
from vllm_ascend.worker.lwd_hash.lwd_up_payload import LwdUpPayloadLayout


class LwdAscendCloudInputAssembler(LwdCloudInputAssembler):
    def __init__(
        self,
        *,
        vllm_config: VllmConfig,
        device: torch.device,
        hidden_size: int,
        max_num_tokens: int,
        enable_lookahead: bool,
        prompt_stage: LwdPromptStage | None = None,
    ) -> None:
        super().__init__(
            device=device,
            hidden_size=hidden_size,
            max_num_tokens=max_num_tokens,
            enable_lookahead=enable_lookahead,
            prompt_stage=prompt_stage,
        )
        self.lwd_hash_state: LwdHashRoutingState | None = None
        self.lwd_engram_inputs: LwdEngramInputs | None = None
        self._lwd_image_spans: dict[str, list[int]] = {}
        self._lwd_prompt_lens: dict[str, int] = {}
        config = vllm_config.model_config.hf_config
        self.up_payload_layout = LwdUpPayloadLayout.from_hf_config(hidden_size, config)
        num_hash_layers = hash_layer_count(config)
        self.num_hash_layers = num_hash_layers
        self.num_experts_per_tok = getattr(config, "num_experts_per_tok", 0)
        if num_hash_layers and vllm_config.lwd_config is not None:
            parallel = vllm_config.parallel_config
            if (
                parallel.data_parallel_size != 1
                or parallel.prefill_context_parallel_size != 1
                or parallel.decode_context_parallel_size != 1
            ):
                raise ValueError("LWD Hash routing requires DP=PCP=DCP=1")
            self.lwd_hash_state = LwdHashRoutingState(
                num_hash_layers,
                config.num_experts_per_tok,
                config.n_routed_experts,
            )
            self._lwd_hash_experts = torch.zeros(
                (max_num_tokens, num_hash_layers, self.num_experts_per_tok),
                dtype=torch.int32,
                device=device,
            )
            self._lwd_hash_prompt_mask = torch.zeros(max_num_tokens, dtype=torch.bool, device=device)
            self._lwd_hash_token_ids = torch.zeros(max_num_tokens, dtype=torch.int64, device=device)
            self._lwd_hash_placeholder_ids = torch.zeros_like(self._lwd_hash_token_ids)
            self._lwd_hash_step_tokens: int | None = None

    def bind_engram_inputs(self, engram_inputs: LwdEngramInputs) -> None:
        depth = engram_inputs.dims.lookback_depth
        if depth != self.up_payload_layout.engram_tail_ids:
            raise ValueError(
                f"[LWD] Engram look-back depth {depth} != UP payload tail ids "
                f"{self.up_payload_layout.engram_tail_ids}"
            )
        self.lwd_engram_inputs = engram_inputs

    def add_engram_request(self, req_id: str, prompt_len: int, spans: list[int]) -> None:
        lwd_check_image_placeholder_spans(req_id, spans, self.lwd_engram_inputs is not None)
        self._lwd_prompt_lens[req_id] = prompt_len
        self._lwd_image_spans.pop(req_id, None)
        if spans:
            self._lwd_image_spans[req_id] = spans

    def release_engram_request(self, req_id: str) -> None:
        self._lwd_prompt_lens.pop(req_id, None)
        self._lwd_image_spans.pop(req_id, None)
        if self.lwd_engram_inputs is not None:
            self.lwd_engram_inputs.release(req_id)

    def image_token_id_at(self, req_id: str, position: int) -> int | None:
        spans = self._lwd_image_spans.get(req_id, ())
        for start, length, token_id in zip(spans[::3], spans[1::3], spans[2::3]):
            if start <= position < start + length:
                return token_id
        return None

    def _up_source_rank(self, connection: LwdConnectionId, ranks: list[int]) -> int:
        if self._up_src_ranks is None:
            return ranks[0]
        return self._up_src_ranks[connection]

    def _harvest_window(
        self,
        plan: list[LwdPromptWindow],
        next_prompt_embeds: torch.Tensor,
        view: LwdCloudBatchView,
        connection: LwdConnectionId,
    ) -> LwdStagedWindow:
        import torch.distributed as dist

        tp = get_tp_group()
        source_rank = self._up_source_rank(connection, tp.ranks)
        # [embed-azy] The H2D copy and the TP broadcast are the two blocking
        # parts of harvesting one window; time them apart.
        started = time.monotonic()
        if source_rank == self._local_rank:
            device_payload, window_index, _ = super()._harvest_window(
                plan,
                next_prompt_embeds,
                view,
                connection,
            )
        else:
            numel = sum(window.rows for window in plan) * self._elements_per_row()
            device_payload = torch.empty(numel, dtype=torch.bfloat16, device=self.device)
            window_index = None
        self._embed_trace.lap("h2d", started)
        if tp.world_size > 1:
            started = time.monotonic()
            dist.broadcast(
                device_payload,
                src=source_rank,
                group=tp.device_group,
                async_op=True,
            ).wait()
            self._embed_trace.lap("broadcast", started)
        return LwdStagedWindow(device_payload, window_index, plan)

    def _broadcast_lookahead(
        self,
        plan: list[LwdPromptWindow],
        next_prompt_embeds: torch.Tensor,
        view: LwdCloudBatchView,
        connection: LwdConnectionId,
    ) -> None:
        if not self.enable_lookahead:
            return
        indices = self._lookahead_indices(plan, view)
        if not indices:
            return
        tp = get_tp_group()
        if tp.world_size == 1:
            return
        import torch.distributed as dist

        index_tensor = torch.tensor(indices, dtype=torch.int64, device=self.device)
        lookahead = next_prompt_embeds.index_select(0, index_tensor)
        dist.broadcast(
            lookahead,
            src=self._up_source_rank(connection, tp.ranks),
            group=tp.device_group,
            async_op=True,
        ).wait()
        next_prompt_embeds.index_copy_(0, index_tensor, lookahead)
        # Non-source ranks skip the local staging copy, so this is where their
        # written rows are recorded for the next step's stale-row cleanup.
        self._lookahead_rows.update(indices)

    def _elements_per_row(self) -> int:
        return self.up_payload_layout.bytes_per_token

    def stage_prompt_window(
        self,
        view: LwdCloudBatchView,
        inputs_embeds: torch.Tensor,
        next_prompt_embeds: torch.Tensor,
        input_ids: torch.Tensor | None = None,
        plan: list[LwdPromptWindow] | None = None,
    ) -> None:
        if plan is None:
            plan = self.prompt_plan(view)
        # Clear the step hash buffers before the inject writes the prompt rows
        # into them, so no row from the previous step reaches forward.
        started = time.monotonic()
        self._begin_hash_batch(view, input_ids)
        self._embed_trace.lap("hash", started)
        super().stage_prompt_window(
            view,
            inputs_embeds,
            next_prompt_embeds,
            input_ids,
            plan=plan,
        )

    def _begin_hash_batch(
        self,
        view: LwdCloudBatchView,
        input_ids: torch.Tensor | None,
    ) -> None:
        if self.lwd_hash_state is None:
            return
        self._lwd_hash_step_tokens = int(view.num_scheduled_tokens.sum())
        self._lwd_hash_prompt_mask.zero_()
        self._lwd_hash_token_ids.zero_()
        self._lwd_hash_experts.zero_()
        if input_ids is not None:
            self._lwd_hash_token_ids[: input_ids.shape[0]].copy_(input_ids)

    def _stage_window_extras(
        self,
        plan: list[LwdPromptWindow],
        device_payload: torch.Tensor,
        embed_offset: int,
    ) -> None:
        tail_offset = embed_offset
        assert self.prompt_stage is not None
        for segment_index, per_row in enumerate(self.up_payload_layout.tail_sizes_per_token):
            if per_row == 0:
                continue
            for window in plan:
                request = self.prompt_stage.take_req(window.req_id)
                assert request is not None
                tail_start, _ = request.tail_range_at(segment_index, window.start, window.rows)
                numel = window.rows * per_row
                device_payload[tail_offset : tail_offset + numel].copy_(
                    request.host[tail_start : tail_start + numel], non_blocking=True
                )
                tail_offset += numel

    def _inject_window_extras(
        self,
        staged: LwdStagedWindow,
        view: LwdCloudBatchView,
    ) -> None:
        layout = self.up_payload_layout
        if layout.num_engram_layers and self.lwd_engram_inputs is None:
            raise RuntimeError("[LWD] MRV2 received Engram hashes without the Engram state")
        total_rows = sum(window.rows for window in staged.plan)
        hash_offset, engram_offset, _ = layout.segment_offsets(total_rows)
        row = 0
        tails: list[tuple[LwdPromptWindow, int]] = []
        for window in staged.plan:
            output = int(view.query_start_loc_np[window.req_index])
            if self.lwd_hash_state is not None:
                tail_start = hash_offset + row * layout.hash_bytes_per_token
                tail_end = tail_start + window.rows * layout.hash_bytes_per_token
                started = time.monotonic()
                expert_ids = self._decode_expert_ids(staged.device_payload[tail_start:tail_end], window.rows)
                self._inj_trace.lap("hash_decode", started)
                # Write the received ids straight into the step buffer. No CPU
                # round trip, so there is no blocking D2H here.
                started = time.monotonic()
                self._lwd_hash_experts[output : output + window.rows].copy_(expert_ids)
                self._lwd_hash_prompt_mask[output : output + window.rows] = True
                self._inj_trace.lap("hash_add", started)
            if self.lwd_engram_inputs is not None:
                tail_start = engram_offset + row * layout.engram_bytes_per_token
                tail_end = tail_start + window.rows * layout.engram_bytes_per_token
                started = time.monotonic()
                hashes = self._decode_engram_hashes(staged.device_payload[tail_start:tail_end], window.rows)
                self._inj_trace.lap("engram_decode", started)
                started = time.monotonic()
                self.lwd_engram_inputs.write_prompt_hashes(window.req_index, output, hashes)
                self._inj_trace.lap("write_hashes", started)
                tails.append((window, row))
            row += window.rows
        if tails:
            started = time.monotonic()
            self._write_prompt_tails(staged, tails)
            self._inj_trace.lap("engram_add", started)

    def _write_prompt_tails(
        self,
        staged: LwdStagedWindow,
        tails: list[tuple[LwdPromptWindow, int]],
    ) -> None:
        """Hand each window's edge-sent tail ids to its Engram record.

        One D2H for the whole window: the ids are per request, so a sync per
        request would reintroduce the host round trip this segment removes.
        """
        assert self.lwd_engram_inputs is not None
        width = self.up_payload_layout.engram_tail_bytes_per_token
        if width:
            base = self.up_payload_layout.segment_offsets(
                sum(window.rows for window in staged.plan)
            )[2]
            values = torch.stack(
                [
                    self._decode_engram_tail_ids(
                        staged.device_payload[base + row * width : base + (row + 1) * width]
                    )
                    for _, row in tails
                ]
            ).cpu().numpy()
        else:
            values = np.zeros((len(tails), 0), dtype=np.int32)
        for (window, _), ids in zip(tails, values):
            self.lwd_engram_inputs.add_prompt_chunk(
                window.req_id,
                self._lwd_prompt_lens[window.req_id],
                self._lwd_image_spans.get(window.req_id, []),
                ids,
            )

    def _decode_engram_tail_ids(self, seg: torch.Tensor) -> torch.Tensor:
        return seg.contiguous().to(torch.uint8).view(torch.int32)

    def _decode_expert_ids(self, seg: torch.Tensor, rows: int) -> torch.Tensor:
        return (
            seg.contiguous()
            .to(torch.uint8)
            .view(torch.int32)
            .view(rows, self.num_hash_layers, self.num_experts_per_tok)
        )

    def _decode_engram_hashes(self, seg: torch.Tensor, rows: int) -> torch.Tensor:
        layout = self.up_payload_layout
        return (
            seg.contiguous()
            .to(torch.uint8)
            .view(torch.int32)
            .view(rows, layout.num_engram_layers, layout.num_engram_cols)
        )

    def clear_hash_step(self) -> None:
        if self.lwd_hash_state is None:
            return
        self._lwd_hash_step_tokens = None
        self._lwd_hash_prompt_mask.zero_()
        self._lwd_hash_token_ids.zero_()

    def release_hash_request(self, req_id: str) -> None:
        if self.lwd_hash_state is not None:
            self.lwd_hash_state.discard(req_id)

    def hash_model_inputs(self, num_tokens: int) -> dict[str, Any]:
        if self.lwd_hash_state is None:
            return {}
        return {"input_ids": self._lwd_hash_placeholder_ids[:num_tokens]}

    def publish_hash_forward_context(self, context: Any, num_tokens: int) -> None:
        if self.lwd_hash_state is None:
            return
        if num_tokens > self.max_num_tokens:
            raise ValueError("[LWD] hash model inputs exceed the fixed buffer")
        step_tokens = self._lwd_hash_step_tokens
        if step_tokens is None:
            self._lwd_hash_token_ids.zero_()
        elif step_tokens > num_tokens:
            raise ValueError("[LWD] hash real rows exceed model input rows")
        context.input_ids = self._lwd_hash_token_ids[:num_tokens]
        context.lwd_hash_expert_ids = self._lwd_hash_experts[:num_tokens]
        context.lwd_hash_prompt_mask = self._lwd_hash_prompt_mask[:num_tokens]
