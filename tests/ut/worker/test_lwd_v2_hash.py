# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.

from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import torch
from vllm.config import VllmConfig
from vllm.config.device import DeviceConfig
from vllm.config.lwd import LwdConnectionId
from vllm.forward_context import set_forward_context
from vllm.v1.worker.gpu.lwd.cloud_input import LwdCloudBatchView, LwdStagedWindow
from vllm.v1.worker.gpu.lwd.down_payload import LwdDownPayloadBuilder
from vllm.v1.worker.gpu.sample.output import SamplerOutput

from vllm_ascend.ascend_forward_context import _EXTRA_CTX
from vllm_ascend.worker.lwd_cloud_model.v2.cloud_input import (
    LwdAscendCloudInputAssembler,
)
from vllm_ascend.worker.lwd_cloud_model.v2.model_runner import (
    LwdAscendCloudModelRunnerV2,
)
from vllm_ascend.worker.lwd_cloud_model.v2.model_state import (
    LwdAscendCloudModelState,
)
from vllm_ascend.worker.lwd_cloud_model.v2.model_wrapper import (
    LwdAscendCloudModelWrapper,
)
from vllm_ascend.worker.lwd_hash.lwd_hash_routing import LwdHashRoutingState
from vllm_ascend.worker.lwd_hash.lwd_up_payload import LwdUpPayloadLayout


def _hash_assembler() -> LwdAscendCloudInputAssembler:
    assembler = LwdAscendCloudInputAssembler.__new__(LwdAscendCloudInputAssembler)
    super(LwdAscendCloudInputAssembler, assembler).__init__(
        device=torch.device("cpu"),
        hidden_size=2,
        max_num_tokens=4,
        enable_lookahead=False,
    )
    assembler.lwd_hash_state = LwdHashRoutingState(1, 1, 8)
    assembler.num_hash_layers = 1
    assembler.lwd_engram_inputs = None
    assembler.num_experts_per_tok = 1
    # One int32 expert id per row: 4 bf16 tail elements next to the embeds.
    assembler.up_payload_layout = LwdUpPayloadLayout(hidden_size=2, num_hash_layers=1, hash_top_k=1)
    assembler._lwd_hash_experts = torch.zeros((4, 1, 1), dtype=torch.int32)
    assembler._lwd_hash_prompt_mask = torch.zeros(4, dtype=torch.bool)
    assembler._lwd_hash_token_ids = torch.zeros(4, dtype=torch.int64)
    assembler._lwd_hash_placeholder_ids = torch.zeros(4, dtype=torch.int64)
    assembler._lwd_hash_step_tokens = None
    return assembler


def _view() -> LwdCloudBatchView:
    return LwdCloudBatchView(
        req_ids=["r1"],
        idx_mapping_np=np.array([0]),
        num_scheduled_tokens=np.array([2], dtype=np.int32),
        num_computed_tokens_np=np.array([4], dtype=np.int32),
        prompt_len_np=np.array([4], dtype=np.int32),
        query_start_loc_np=np.array([0, 2], dtype=np.int32),
    )


class _Model(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.logits_calls = 0

    def forward(self, *, inputs_embeds, **kwargs):
        return inputs_embeds

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        self.logits_calls += 1
        return hidden_states * 2


def _wrapper() -> tuple[LwdAscendCloudModelWrapper, LwdAscendCloudInputAssembler, _Model]:
    assembler = _hash_assembler()
    state = LwdAscendCloudModelState.__new__(LwdAscendCloudModelState)
    state.lwd_input_assembler = assembler
    model = _Model()
    return LwdAscendCloudModelWrapper(model, state), assembler, model


def test_real_hash_batch_preserves_ids_and_fixed_addresses() -> None:
    wrapper, assembler, model = _wrapper()
    inputs = torch.zeros((4, 2), dtype=torch.bfloat16)
    addresses = (assembler._lwd_hash_token_ids.data_ptr(), assembler._lwd_hash_experts.data_ptr())

    for token_ids in ([5, 6], [3, 7]):
        assembler._prepare_hash_batch(_view(), torch.tensor(token_ids))
        with set_forward_context(None, VllmConfig(device_config=DeviceConfig(device="cpu")), num_tokens=4):
            wrapper(input_ids=None, inputs_embeds=inputs)
            assert _EXTRA_CTX.input_ids[:2].tolist() == token_ids
            assert _EXTRA_CTX.input_ids.data_ptr() == addresses[0]
            assert _EXTRA_CTX.lwd_hash_expert_ids.data_ptr() == addresses[1]
            assert not _EXTRA_CTX.lwd_hash_prompt_mask.any()
            assert wrapper.compute_logits(torch.tensor([2])).item() == 4

    assert model.logits_calls == 2


def test_resumed_hash_batch_stops_at_prompt_boundary() -> None:
    assembler = _hash_assembler()
    assembler.lwd_hash_state.add_chunk("r1", 4, 0, torch.arange(4, dtype=torch.int32).reshape(4, 1, 1))
    view = _view()._replace(
        num_computed_tokens_np=np.array([3], dtype=np.int32),
        prompt_len_np=np.array([4], dtype=np.int32),
    )

    assembler._prepare_hash_batch(view, torch.tensor([7, 8], dtype=torch.int64))

    assert assembler._lwd_hash_prompt_mask[:2].tolist() == [True, False]
    assert assembler._lwd_hash_experts[:2, 0, 0].tolist() == [3, 0]


def test_prompt_windows_populate_hash_ids_before_batch_assembly(monkeypatch) -> None:
    assembler = _hash_assembler()
    embeds = torch.zeros((4, 2), dtype=torch.bfloat16)
    lookahead = torch.zeros((1, 2), dtype=torch.bfloat16)
    monkeypatch.setattr("torch.cuda.Event", lambda: SimpleNamespace(record=lambda: None))

    def harvest(plan, next_prompt_embeds, view, connection):
        ids = torch.tensor([[[3 + plan[0].start]], [[4 + plan[0].start]]], dtype=torch.int32)
        tail = ids.contiguous().view(torch.uint8).flatten().to(torch.bfloat16)
        payload = torch.cat([torch.ones(4, dtype=torch.bfloat16), tail])
        return LwdStagedWindow(payload, 0, plan)

    monkeypatch.setattr(assembler, "_harvest_window", harvest)
    addresses = (assembler._lwd_hash_experts.data_ptr(), assembler._lwd_hash_prompt_mask.data_ptr())
    for start in (0, 2):
        view = _view()._replace(num_computed_tokens_np=np.array([start], dtype=np.int32))
        assembler.stage_prompt_window(view, embeds, lookahead, torch.tensor([0, 0]))
        assert assembler._lwd_hash_experts[:2, 0, 0].tolist() == [3 + start, 4 + start]
        assert assembler._lwd_hash_prompt_mask.tolist() == [True, True, False, False]
        assert embeds[:2].tolist() == [[1, 1], [1, 1]]
        assert (assembler._lwd_hash_experts.data_ptr(), assembler._lwd_hash_prompt_mask.data_ptr()) == addresses

    assembler.stage_prompt_window(_view(), embeds, lookahead, torch.tensor([5, 6]))
    assert not assembler._lwd_hash_prompt_mask.any()
    assert assembler._lwd_hash_token_ids[:2].tolist() == [5, 6]


def test_dummy_hash_batch_does_not_reuse_real_mask() -> None:
    wrapper, assembler, _ = _wrapper()
    assert assembler.lwd_hash_state is not None
    assembler.lwd_hash_state.add_chunk("r1", 4, 0, torch.tensor([[[3]], [[4]]]))
    view = _view()._replace(num_computed_tokens_np=np.array([0], dtype=np.int32))
    assembler._prepare_hash_batch(view, torch.tensor([5, 6]))
    assembler.clear_hash_step()

    with set_forward_context(None, VllmConfig(device_config=DeviceConfig(device="cpu")), num_tokens=4):
        wrapper(input_ids=None, inputs_embeds=torch.zeros((4, 2), dtype=torch.bfloat16))
        assert not _EXTRA_CTX.lwd_hash_prompt_mask.any()
        assert not _EXTRA_CTX.input_ids.any()


def test_lmhead_tp_captures_trimmed_logits_and_routes_connections(monkeypatch) -> None:
    runner = LwdAscendCloudModelRunnerV2.__new__(LwdAscendCloudModelRunnerV2)
    model = _Model()
    state = LwdAscendCloudModelState.__new__(LwdAscendCloudModelState)
    state.model = model
    state._lwd_sample_logits = None
    runner.model_state = state
    runner._lwd_down_builder = LwdDownPayloadBuilder(torch.device("cpu"))
    runner.max_num_reqs = 2
    runner.decode_query_len = 2
    runner.worker = SimpleNamespace(
        _lwd_connections=[
            LwdConnectionId(0, 0, 0),
            LwdConnectionId(1, 0, 0),
        ]
    )
    sampler_output = SamplerOutput(
        sampled_token_ids=torch.tensor([[0], [1]]),
        logprobs_tensors=None,
        num_nans=None,
        num_sampled=torch.ones(2, dtype=torch.int32),
        num_rejected=torch.zeros(2, dtype=torch.int32),
    )
    runner.sampler = Mock(return_value=sampler_output)
    runner.rejection_sampler = None
    batch = SimpleNamespace(
        logits_indices=torch.tensor([1, 3]),
        req_ids=["e0-a", "e1-b"],
        idx_mapping_np=np.array([0, 1]),
        num_draft_tokens=0,
        num_draft_tokens_per_req=None,
    )
    monkeypatch.setattr("vllm_ascend.worker.v2.model_runner.lmhead_tp_enable", lambda: True)
    monkeypatch.setattr(
        "vllm.v1.worker.gpu.lwd.model_runner.get_tp_group",
        lambda: SimpleNamespace(is_first_rank=False, rank_in_group=0),
    )
    monkeypatch.setattr("torch.cuda.Event", lambda: SimpleNamespace(record=lambda: None))

    runner.sample(torch.arange(8).view(4, 2), batch, None)

    assert model.logits_calls == 1
    captured = state.take_lwd_sample_logits()
    assert captured is not None
    assert captured.tolist() == [[4, 6], [12, 14]]
    assert runner.sampler.call_args.args[0] is captured
    payloads = runner.take_lwd_pending_down_payload()
    assert payloads is not None
    assert [payload.connection.edge_id for payload in payloads] == [0, 1]
    assert [payload.req_ids for payload in payloads] == [["e0-a"], ["e1-b"]]
    assert [payload.hidden.tolist() for payload in payloads] == [[[2, 3]], [[6, 7]]]


def test_disabled_embed_inject_stages_only_the_hash_tail(monkeypatch) -> None:
    """开关关闭:payload 只剩 hash expert id 段,embedding 不再注入。"""
    monkeypatch.setenv("VLLM_ASCEND_LWD_DISABLE_EMBED_INJECT", "1")
    assembler = _hash_assembler()
    assert not assembler.injects_prompt_embeddings
    assembler._lwd_image_spans = {}
    assembler._lwd_prompt_lens = {}
    # Only the hash expert id tail travels: 4 bf16 elements per row.
    assert assembler._elements_per_row() == 4
    embeds = torch.zeros((4, 2), dtype=torch.bfloat16)
    lookahead = torch.zeros((1, 2), dtype=torch.bfloat16)
    monkeypatch.setattr("torch.cuda.Event", lambda: SimpleNamespace(record=lambda: None))

    def harvest(plan, next_prompt_embeds, view, connection):
        ids = torch.tensor([[[3 + plan[0].start]], [[4 + plan[0].start]]], dtype=torch.int32)
        return LwdStagedWindow(ids.contiguous().view(torch.uint8).flatten().to(torch.bfloat16), 0, plan)

    monkeypatch.setattr(assembler, "_harvest_window", harvest)

    prompt_view = _view()._replace(num_computed_tokens_np=np.array([0], dtype=np.int32))
    assembler.stage_prompt_window(prompt_view, embeds, lookahead, torch.tensor([0, 0]))

    assert assembler._lwd_hash_experts[:2, 0, 0].tolist() == [3, 4]
    assert assembler._lwd_hash_prompt_mask.tolist() == [True, True, False, False]
    # The local embeddings are not overwritten by the UP payload.
    assert not embeds.any()
