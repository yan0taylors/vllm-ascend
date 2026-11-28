# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""LWD debug facilities (mirrors vllm-side ``vllm/v1/lwd_debug``).

- ``lwd_layer_trace``: edge-cloud vs centralized per-layer checksum
  parity (env-gated, zero overhead when off)
- ``lwd_perf_trace``: the ``[LWD][azy]`` performance trace of the decode
  step (``VLLM_LWD_PERF_TRACE``, debug branches only)
"""
