# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Startup log for blocks that a replication switch builds whole on every TP rank."""

from collections.abc import Iterable

import torch.nn as nn

from vllm.distributed import get_tensor_model_parallel_world_size
from vllm.logger import init_logger
from vllm.model_executor.layers.linear import LinearBase

logger = init_logger(__name__)


def replicated_weight_bytes(block: nn.Module, skip: tuple[str, ...] = ()) -> int:
    """Bytes of the linear layers built whole (disable_tp) inside `block`.

    `skip` names layers that plain TP already keeps whole, so they cost nothing extra.
    """
    total = 0
    for name, module in block.named_modules():
        if not isinstance(module, LinearBase) or not module.disable_tp:
            continue
        if any(s in name for s in skip):
            continue
        total += sum(
            p.numel() * p.element_size() for p in module.parameters(recurse=False)
        )
    return total


_pending: list[tuple[str, list[nn.Module], tuple[str, ...], tuple[str, ...]]] = []


def log_tp_replication(
    what: str,
    layers: Iterable[nn.Module],
    attrs: tuple[str, ...],
    skip: tuple[str, ...] = (),
) -> None:
    """Queue a log line on what is replicated, in how many layers, and its cost.

    `attrs` names the replicated block in each decoder layer (e.g. "self_attn");
    layers without such a block, or with nothing built whole, are not counted.
    The line is emitted by `emit_tp_replication_logs` once the weights are loaded
    and processed, because processing can change their size (e.g. FP8 to BF16).
    """
    if get_tensor_model_parallel_world_size() > 1:
        _pending.append((what, list(layers), attrs, skip))


def emit_tp_replication_logs() -> None:
    """Log the queued replication lines with the final weight sizes."""
    tp_size = get_tensor_model_parallel_world_size()
    while _pending:
        what, layers, attrs, skip = _pending.pop(0)
        per_layer = [
            sum(
                replicated_weight_bytes(getattr(layer, a), skip)
                for a in attrs
                if isinstance(getattr(layer, a, None), nn.Module)
            )
            for layer in layers
        ]
        nbytes = sum(per_layer)
        logger.info(
            "TP replication: %s built whole on every rank in %d layers; %.2f GiB "
            "replicated, %.2f GiB more weights per rank than plain TP=%d.",
            what,
            sum(1 for b in per_layer if b),
            nbytes / 2**30,
            nbytes * (1 - 1 / tp_size) / 2**30,
            tp_size,
        )
