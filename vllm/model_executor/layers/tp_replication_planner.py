# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Per-layer choice of which blocks to replicate on every TP rank.

Replicating a block (building it whole with disable_tp) drops the all-reduce after
it, at the cost of more weight memory and more bytes read per step. Which layers are
worth it depends on the links and the GPU, so under VLLM_TP_REPLICATION_PLAN=auto the
choice is made at model build time from measurements taken on this machine:

1. Calibrate: time the TP all-reduce at the message sizes a decode step uses (in a
   CUDA graph when possible) and the HBM bandwidth.
2. Agree: one all_gather_object over the TP group; every rank keeps the slowest
   all-reduce and the lowest bandwidth seen, so all ranks solve the same problem.
3. Solve: 0/1 knapsack over the candidate blocks, gain = all-reduce time saved minus
   the extra weight read time, weight = extra bytes per rank, capacity = what is
   left once the TP weights, the KV of VLLM_TP_REPLICATION_SESSIONS sessions and the
   activations are counted (or VLLM_TP_REPLICATION_BUDGET_GIB, if sessions are 0).
   With VLLM_TP_REPLICATION_KV_OFFLOAD_GIB, replication may also push idle sessions'
   KV to host RAM, each byte paying its reload when the session resumes.

VLLM_TP_REPLICATION_PLAN can also name the layers ("dsa_attn:0-39,45;kind:...").
Unset, models keep their per-model replication switches.
"""

import json
import math
import statistics
import time
from collections.abc import Iterable
from dataclasses import dataclass, field

import torch

import vllm.envs as envs
from vllm.logger import init_logger

logger = init_logger(__name__)


@dataclass(frozen=True)
class Block:
    """A block that can be built whole on every TP rank."""

    kind: str
    layer_idx: int
    # Weight bytes per rank added by replicating it.
    extra_bytes: int
    # All-reduce message dropped per decode step.
    ar_bytes: int


@dataclass
class Calibration:
    # All-reduce message bytes -> seconds per all-reduce.
    ar_s: dict[int, float] = field(default_factory=dict)
    hbm_bytes_per_s: float = 0.0
    # From the startup probe (tp_replication_probe), when it ran.
    act_peak_bytes: int | None = None
    layer_gain_s: float | None = None
    tp_weight_bytes: int | None = None
    # Paid once if any block is replicated (e.g. the canonical sparse top-k).
    fixed_cost_s: float | None = None
    # Host-to-device copy bandwidth, measured when KV offload is on.
    h2d_bytes_per_s: float = 0.0


def merge_calibrations(cals: Iterable[Calibration]) -> Calibration:
    """Conservative union of per-rank measurements: slowest AR, lowest bandwidth."""
    cals = list(cals)
    acts = [c.act_peak_bytes for c in cals if c.act_peak_bytes is not None]
    gains = [c.layer_gain_s for c in cals if c.layer_gain_s is not None]
    weights = [c.tp_weight_bytes for c in cals if c.tp_weight_bytes is not None]
    fixed = [c.fixed_cost_s for c in cals if c.fixed_cost_s is not None]
    h2d = [c.h2d_bytes_per_s for c in cals if c.h2d_bytes_per_s > 0]
    merged = Calibration(
        hbm_bytes_per_s=min(c.hbm_bytes_per_s for c in cals),
        h2d_bytes_per_s=min(h2d) if h2d else 0.0,
        act_peak_bytes=max(acts) if acts else None,
        layer_gain_s=min(gains) if gains else None,
        tp_weight_bytes=max(weights) if weights else None,
        fixed_cost_s=max(fixed) if fixed else None,
    )
    for size in sorted(set().union(*(c.ar_s for c in cals))):
        merged.ar_s[size] = max(c.ar_s.get(size, 0.0) for c in cals)
    return merged


def block_gain_s(block: Block, cal: Calibration) -> float:
    """Seconds saved per decode step by replicating `block`.

    Measured by the probe when it ran (one value for every layer), otherwise
    modeled: all-reduce saved minus the extra weight bytes read.
    """
    if cal.layer_gain_s is not None:
        return cal.layer_gain_s
    return cal.ar_s[block.ar_bytes] - block.extra_bytes / cal.hbm_bytes_per_s


def solve(
    blocks: list[Block],
    cal: Calibration,
    budget_bytes: int,
    spill_bytes: int = 0,
    spill_s_per_byte: float = 0.0,
) -> tuple[frozenset[tuple[str, int]], float, int]:
    """0/1 knapsack: blocks to replicate, seconds saved per step, bytes used.

    Up to `spill_bytes` past the budget may be used at `spill_s_per_byte` each
    (KV pushed to host RAM): the saving is net of it. Deterministic for equal
    inputs (ranks solve on their own and must agree).
    """
    items = sorted(
        (b for b in blocks if block_gain_s(b, cal) > 0),
        key=lambda b: (b.kind, b.layer_idx),
    )
    budget_bytes = max(budget_bytes, 0)
    total = budget_bytes + max(spill_bytes, 0)
    if not items or total <= 0:
        return frozenset(), 0.0, 0
    # Weights in units of `quantum` bytes, rounded up so the plan never overshoots.
    quantum = max(1 << 20, total // 4096)
    cap = total // quantum
    weights = [math.ceil(b.extra_bytes / quantum) for b in items]
    best = [0.0] * (cap + 1)
    took = [[False] * (cap + 1) for _ in items]
    for i, (b, w) in enumerate(zip(items, weights)):
        g = block_gain_s(b, cal)
        for c in range(cap, w - 1, -1):
            if best[c - w] + g > best[c]:
                best[c] = best[c - w] + g
                took[i][c] = True

    # The spill cost is linear past the budget: pick the best capacity net of it
    # (charged on the rounded-up capacity, so never underestimated).
    def net(c: int) -> float:
        return best[c] - max(0, c * quantum - budget_bytes) * spill_s_per_byte

    c = max(range(cap + 1), key=lambda c: (net(c), -c))
    chosen = []
    for i in range(len(items) - 1, -1, -1):
        if took[i][c]:
            chosen.append(items[i])
            c -= weights[i]
    used = sum(b.extra_bytes for b in chosen)
    saved = sum(block_gain_s(b, cal) for b in chosen)
    saved -= max(0, used - budget_bytes) * spill_s_per_byte
    return frozenset((b.kind, b.layer_idx) for b in chosen), saved, used


def solve_with_fixed_cost(
    blocks: list[Block],
    cal: Calibration,
    budget_bytes: int,
    spill_bytes: int = 0,
    spill_s_per_byte: float = 0.0,
) -> tuple[frozenset[tuple[str, int]], float, int]:
    """`solve`, then replicate nothing unless the plan beats the fixed cost that
    replicating anything pays (`cal.fixed_cost_s`); the saving is net of it."""
    chosen, saved, used = solve(
        blocks, cal, budget_bytes, spill_bytes, spill_s_per_byte
    )
    fixed = cal.fixed_cost_s or 0.0
    if chosen and saved <= fixed:
        logger.info(
            "TP replication plan: the best plan saves %.3f ms but replicating at "
            "all costs %.3f ms (canonical sparse top-k); replicating nothing.",
            saved * 1e3,
            fixed * 1e3,
        )
        return frozenset(), 0.0, 0
    return chosen, saved - (fixed if chosen else 0.0), used


def parse_spec(spec: str) -> dict[str, set[int]]:
    """Parse "kind:0-3,7;other:1" into {"kind": {0, 1, 2, 3, 7}, "other": {1}}.

    Kind "*" matches every kind; "none" replicates nothing.
    """
    plan: dict[str, set[int]] = {}
    if spec.strip() == "none":
        return plan
    for part in filter(None, (p.strip() for p in spec.split(";"))):
        kind, _, ranges = part.partition(":")
        layers = plan.setdefault(kind.strip(), set())
        for r in filter(None, (r.strip() for r in ranges.split(","))):
            lo, _, hi = r.partition("-")
            layers.update(range(int(lo), int(hi or lo) + 1))
    return plan


# Decisions of this process: kind -> layers to replicate.
_plan: dict[str, set[int]] = {}
_budget_used: int = 0


def _spilled() -> int:
    return _assumed.get("spilled", 0)


def mode() -> str:
    """Plan mode: empty (per-model switches), "auto", or an explicit layer spec."""
    return envs.VLLM_TP_REPLICATION_PLAN.strip()


def should_replicate(kind: str, layer_idx: int, legacy: bool) -> bool:
    """Whether layer `layer_idx`'s `kind` block is built whole on every rank.

    `legacy` is the model's own switch, used when no plan is set.
    """
    m = mode()
    if not m:
        return legacy
    if m != "auto" and not _plan:
        _plan.update(parse_spec(m) or {"none": set()})
    return layer_idx in _plan.get(kind, ()) or layer_idx in _plan.get("*", ())


# Memory besides weights and KV (activations, CUDA graphs, non-torch), measured on
# GB300 with GLM-5.3: GiB, GiB per 1024 batched tokens (0.225) plus per 1024
# tokens at the MoE (0.19, the same tokens under TP). The probe measures it.
ACT_FIXED_GIB, ACT_PER_KTOK_GIB = 1.08, 0.225 + 0.19


def memory_budget(
    vllm_config,
    kv_bytes_per_token: int,
    act_bytes: int | None = None,
    weight_bytes: int | None = None,
    layer_kv_bytes_per_token: int = 0,
) -> int:
    """Extra weight bytes per rank that replication may spend.

    With VLLM_TP_REPLICATION_SESSIONS = N > 0, the budget is what is left of the
    usable memory after the plain-TP weights (`weight_bytes` from the probe, else
    estimated from the checkpoint), the KV of N sessions of
    VLLM_TP_REPLICATION_SESSION_TOKENS tokens (default max_model_len) at
    `kv_bytes_per_token` (all layers of the rank), and the reserve for
    activations, CUDA graphs and non-torch memory (`act_bytes` from the probe,
    else the lab estimate).
    Otherwise it is VLLM_TP_REPLICATION_BUDGET_GIB.
    """
    sessions = envs.VLLM_TP_REPLICATION_SESSIONS
    if sessions <= 0:
        return int(envs.VLLM_TP_REPLICATION_BUDGET_GIB * 2**30)
    cc, pc = vllm_config.cache_config, vllm_config.parallel_config
    util = cc.resolved_gpu_memory_utilization
    dev = torch.accelerator.current_device_index()
    usable = torch.cuda.get_device_properties(dev).total_memory * util
    weights = (
        weight_bytes
        if weight_bytes is not None
        else checkpoint_bytes(vllm_config)
        / (pc.tensor_parallel_size * pc.pipeline_parallel_size)
    )
    tokens = (
        envs.VLLM_TP_REPLICATION_SESSION_TOKENS
        or vllm_config.model_config.max_model_len
    )
    draft_w, draft_kv = draft_memory(
        vllm_config, layer_kv_bytes_per_token, with_mtp_weights=weight_bytes is not None
    )
    weights += draft_w
    kv = sessions * tokens * (kv_bytes_per_token + draft_kv)
    if fixed_kv := getattr(cc, "kv_cache_memory_bytes", None):
        # --kv-cache-memory-bytes fixes the KV per rank; the sessions don't size it.
        logger.info(
            "TP replication budget: KV fixed at %.2f GiB by --kv-cache-memory-bytes "
            "(the sessions would need %.2f GiB).",
            fixed_kv / 2**30,
            kv / 2**30,
        )
        kv = fixed_kv
        _assumed["kv_fixed"] = 1
    mbt = vllm_config.scheduler_config.max_num_batched_tokens
    act = (
        act_bytes
        if act_bytes is not None
        else (ACT_FIXED_GIB + ACT_PER_KTOK_GIB * mbt / 1024) * 2**30
    )
    budget = int(usable - weights - kv - act)
    # KV that earlier plans pushed to host RAM is not on the GPU.
    _assumed.update(
        act_bytes=int(act), kv_bytes=int(kv) - _spilled(), sessions=sessions
    )
    _assumed["tokens"] = tokens
    logger.info(
        "TP replication budget: %.2f GiB usable - %.2f GiB TP weights (%s) - %.2f "
        "GiB KV (%d sessions x %d tokens x %d B/token) - %.2f GiB activations and "
        "graphs (%s) = %.2f GiB. Draft: %.2f GiB weights, %d B/token KV.",
        usable / 2**30,
        weights / 2**30,
        "probe" if weight_bytes is not None else "checkpoint",
        kv / 2**30,
        sessions,
        tokens,
        kv_bytes_per_token,
        act / 2**30,
        "probe" if act_bytes is not None else "estimate",
        budget / 2**30,
        draft_w / 2**30,
        draft_kv,
    )
    return max(budget, 0)


def draft_memory(
    vllm_config, layer_kv_bytes_per_token: int, with_mtp_weights: bool
) -> tuple[float, int]:
    """Per-rank weight bytes and KV bytes per token of the speculative drafter.

    MTP-style drafters (layers past num_hidden_layers of the target checkpoint)
    hold one target layer's KV per draft layer; their weights count here only
    when the target weights were measured without them (`with_mtp_weights`).
    A separate draft checkpoint: its safetensors, and the KV of its config.
    """
    sc = getattr(vllm_config, "speculative_config", None)
    if sc is None:
        return 0.0, 0
    mc = vllm_config.model_config
    tp = getattr(sc, "draft_tensor_parallel_size", None) or (
        vllm_config.parallel_config.tensor_parallel_size
    )
    dm = getattr(sc, "draft_model_config", None)
    if dm is None or str(dm.model) == str(mc.model):
        n = getattr(mc.hf_config, "num_nextn_predict_layers", 0) or 1
        weights = (
            checkpoint_bytes(vllm_config, mtp_only=True) if with_mtp_weights else 0
        )
        return weights / tp, n * layer_kv_bytes_per_token
    hf = dm.hf_config
    itemsize = 1 if "fp8" in str(vllm_config.cache_config.cache_dtype) else 2
    if getattr(hf, "kv_lora_rank", None):
        per_layer = (hf.kv_lora_rank + hf.qk_rope_head_dim) * itemsize
    else:
        kv_heads = getattr(hf, "num_key_value_heads", hf.num_attention_heads)
        head_dim = (
            getattr(hf, "head_dim", None) or hf.hidden_size // hf.num_attention_heads
        )
        per_layer = 2 * max(1, kv_heads // tp) * head_dim * itemsize
    weights = safetensors_bytes(str(dm.model)) / tp
    return weights, hf.num_hidden_layers * per_layer


# What the budget assumed, checked once vLLM has profiled the real model.
_assumed: dict[str, int] = {}


def kv_spill(cal: Calibration) -> tuple[int, float]:
    """Idle sessions' KV bytes per rank that replication may push to host RAM,
    and the cost of each in the objective's seconds.

    Of the VLLM_TP_REPLICATION_SESSIONS sessions, the DECODE_BS running ones keep
    their KV on the GPU; the idle ones may hold theirs in the host pool
    (VLLM_TP_REPLICATION_KV_OFFLOAD_GIB per rank, e.g. vLLM's KV offloading). A
    request then finds its session's KV on the host with probability spilled /
    idle KV and reloads all of it: spilled / ((sessions - running) x H2D
    bandwidth) seconds per request.
    """
    gib = envs.VLLM_TP_REPLICATION_KV_OFFLOAD_GIB
    sessions = envs.VLLM_TP_REPLICATION_SESSIONS
    running = max(envs.VLLM_TP_REPLICATION_DECODE_BS, 1)
    if gib <= 0 or sessions <= running or not _assumed or "kv_fixed" in _assumed:
        return 0, 0.0
    if cal.h2d_bytes_per_s <= 0:
        return 0, 0.0
    if _objective.startswith("request"):
        requests_per_unit = 1.0
    elif osl := envs.VLLM_TP_REPLICATION_OSL:
        # Per decode step: a request spans OSL / (1 + accepted) steps.
        requests_per_unit = (1 + max(envs.VLLM_TP_REPLICATION_SPEC_ACCEPT, 0)) / osl
    else:
        logger.info(
            "TP replication: KV offload not modeled without VLLM_TP_REPLICATION_OSL."
        )
        return 0, 0.0
    idle = (_assumed["kv_bytes"] + _spilled()) * (sessions - running) // sessions
    spill = min(int(gib * 2**30), idle)
    cost = requests_per_unit / ((sessions - running) * cal.h2d_bytes_per_s)
    return spill, cost


def check_after_profile(reserve_bytes: int, kv_available_bytes: int) -> None:
    """Warn if the real profile run breaks what the plan assumed.

    `reserve_bytes`: requested memory minus weights minus KV, as vLLM sized it.
    """
    if not _assumed:
        return
    if reserve_bytes > _assumed["act_bytes"] * 1.05:
        logger.warning(
            "TP replication: activations, graphs and non-torch memory took %.2f "
            "GiB, the plan assumed %.2f GiB; rerun the probe for this setup.",
            reserve_bytes / 2**30,
            _assumed["act_bytes"] / 2**30,
        )
    if kv_available_bytes < _assumed["kv_bytes"]:
        logger.warning(
            "TP replication: %.2f GiB KV left, %d sessions x %d tokens need %.2f "
            "GiB; lower VLLM_TP_REPLICATION_SESSIONS or the plan's budget.",
            kv_available_bytes / 2**30,
            _assumed["sessions"],
            _assumed["tokens"],
            _assumed["kv_bytes"] / 2**30,
        )
    else:
        logger.info(
            "TP replication: %.2f GiB KV left for the %d sessions x %d tokens "
            "planned (%.2f GiB).",
            kv_available_bytes / 2**30,
            _assumed["sessions"],
            _assumed["tokens"],
            _assumed["kv_bytes"] / 2**30,
        )


def safetensors_bytes(path: str, keep=lambda name: True) -> int:
    """Bytes of the tensors `keep` accepts in the local safetensors under `path`
    (read from the headers only); 0 when there are none."""
    import glob
    import os
    import struct

    total = 0
    for f_path in glob.glob(os.path.join(path, "*.safetensors")):
        with open(f_path, "rb") as f:
            (size,) = struct.unpack("<Q", f.read(8))
            header = json.loads(f.read(size))
        for name, meta in header.items():
            if name != "__metadata__" and keep(name):
                start, end = meta["data_offsets"]
                total += end - start
    return total


def checkpoint_bytes(vllm_config, mtp_only: bool = False) -> int:
    """Checkpoint weight bytes the model loads.

    For a local checkpoint, the safetensors headers give every tensor's size, and
    tensors of layers past num_hidden_layers (MTP) are left out unless speculative
    decoding loads them (`mtp_only`: those alone). Otherwise, the safetensors
    index's total_size.
    """
    import regex as re

    from vllm.transformers_utils.repo_utils import get_hf_file_to_dict

    mc = vllm_config.model_config
    n = mc.hf_config.num_hidden_layers
    with_mtp = vllm_config.speculative_config is not None
    layer = re.compile(r"\.layers\.(\d+)\.")

    def keep(name: str) -> bool:
        m = layer.search(name)
        mtp = m is not None and int(m.group(1)) >= n
        return mtp if mtp_only else (with_mtp or not mtp)

    if total := safetensors_bytes(str(mc.model), keep):
        return total
    if mtp_only:
        return 0
    index = get_hf_file_to_dict("model.safetensors.index.json", mc.model, mc.revision)
    if index and index.get("metadata", {}).get("total_size"):
        return int(index["metadata"]["total_size"])
    raise ValueError(
        "VLLM_TP_REPLICATION_SESSIONS needs the checkpoint size: no local "
        "safetensors or index; run the probe or set VLLM_TP_REPLICATION_BUDGET_GIB."
    )


def plan_blocks(
    blocks: list[Block],
    vllm_config,
    kv_bytes_per_token: int,
    layer_kv_bytes_per_token: int = 0,
) -> None:
    """Under "auto", calibrate, agree across TP ranks and choose among `blocks`.

    `kv_bytes_per_token` (all layers of the rank) sizes the KV the budget must
    leave (see `memory_budget`); budget spent by earlier calls is taken off.
    `layer_kv_bytes_per_token`: one full target layer's, for MTP draft layers.
    """
    global _budget_used
    if mode() != "auto" or not blocks:
        return
    from vllm.distributed import get_tensor_model_parallel_world_size

    if get_tensor_model_parallel_world_size() == 1:
        return
    start = time.perf_counter()
    cal = calibrate(sorted({b.ar_bytes for b in blocks}))
    apply_probe(cal, vllm_config)
    cal = agree(cal)
    budget = (
        memory_budget(
            vllm_config,
            kv_bytes_per_token,
            cal.act_peak_bytes,
            cal.tp_weight_bytes,
            layer_kv_bytes_per_token,
        )
        - _budget_used
    )
    spill, spill_cost = kv_spill(cal)
    chosen, saved, used = solve_with_fixed_cost(
        blocks, cal, budget, max(spill - _spilled(), 0), spill_cost
    )
    spilled = max(0, used - max(budget, 0))
    if spilled:
        # The GPU now holds that much less KV: the profile check expects it.
        _assumed["kv_bytes"] -= spilled
        _assumed["spilled"] = _spilled() + spilled
        logger.info(
            "TP replication plan: %.2f GiB of idle sessions' KV goes to host RAM, "
            "%.1f us of reloads per %s at %.1f GB/s H2D.",
            spilled / 2**30,
            spilled * spill_cost * 1e6,
            _objective,
            cal.h2d_bytes_per_s / 1e9,
        )
    _budget_used += used
    for kind, idx in chosen:
        _plan.setdefault(kind, set()).add(idx)
    for kind in sorted({b.kind for b in blocks}):
        layers = sorted(_plan.get(kind, ()))
        logger.info(
            "TP replication plan: %s replicated in %d/%d layers %s.",
            kind,
            len(layers),
            sum(1 for b in blocks if b.kind == kind),
            _ranges(layers),
        )
    logger.info(
        "TP replication plan: %.3f ms saved per %s, %.2f GiB of %.2f GiB "
        "budget used; AR %s, HBM %.0f GB/s; calibrated and solved in %.2f s.",
        saved * 1e3,
        _objective,
        used / 2**30,
        budget / 2**30,
        ", ".join(f"{s} B {t * 1e6:.1f} us" for s, t in cal.ar_s.items()),
        cal.hbm_bytes_per_s / 1e9,
        time.perf_counter() - start,
    )


def apply_probe(cal: Calibration, vllm_config) -> None:
    """Fill `cal` from the startup probe's result, if one matches this setup."""
    from vllm.model_executor.layers import tp_replication_probe

    result = tp_replication_probe.load_result(vllm_config)
    if result is None:
        logger.info(
            "TP replication: no probe result (VLLM_TP_REPLICATION_PROBE_RESULT); "
            "activations estimated and gains modeled."
        )
        return
    cal.act_peak_bytes = max(result["reserve_bytes"].values())
    # Real decoder layers past the probe's take the size of its last one.
    lb = result["layer_bytes"]
    n = vllm_config.model_config.hf_config.num_hidden_layers
    if lb and vllm_config.parallel_config.pipeline_parallel_size == 1:
        cal.tp_weight_bytes = result["other_weight_bytes"] + sum(
            lb[min(i, len(lb) - 1)] for i in range(n)
        )
    step = result["step_s"]
    if step.get("tp") is not None and step.get("rep") is not None:
        _apply_probe_gains(cal, result, vllm_config)
    logger.info(
        "TP replication probe: decode step %s s at bs %d, ctx %d; prefill chunk %s "
        "s; %d layers; activations, graphs and non-torch %.2f GiB.",
        step,
        result["decode_bs"],
        result["ctx"],
        result.get("prefill_s"),
        result["layers"],
        cal.act_peak_bytes / 2**30,
    )


# What the gains are per: "decode step", or "request" when ISL/OSL weight them.
_objective = "decode step"


def _apply_probe_gains(cal: Calibration, result: dict, vllm_config) -> None:
    """Per-layer gain and fixed cost from the probe, per request when
    VLLM_TP_REPLICATION_ISL/OSL say what a request is, else per decode step.

    A request = ceil(ISL / max_num_batched_tokens) prefill chunks + OSL decode
    steps. Replicating any layer turns the canonical sparse top-k on and ShardQ
    off: a fixed cost, "tpdet_noshardq" - "tp". Per-layer gain: that - "rep".
    """
    global _objective
    layers = result["layers"]
    already_canonical = envs.VLLM_DETERMINISTIC_SPARSE_TOPK or envs.VLLM_BATCH_INVARIANT

    def phase(times: dict | None, what: str) -> tuple[float, float]:
        if not times or times.get("rep") is None:
            return 0.0, 0.0
        det, nsq = times.get("tpdet"), times.get("tpdet_noshardq")
        base = nsq or det or times["tp"]
        gain = probe_layer_gain_s(base, times["rep"], layers)
        if det and nsq and times.get("tp_noshardq"):
            # Plan "none" runs the better of ShardQ on and off: on a slow link
            # ShardQ can lose, and turning it off needs no replication.
            on, off = (
                (det, nsq) if already_canonical else (times["tp"], times["tp_noshardq"])
            )
            shardq_loss = probe_layer_gain_s(on, off, 1)
            if shardq_loss > 0:
                logger.warning(
                    "TP replication probe: ShardQ slows the %s by %.1f us (%.0f%%) "
                    "here; plans are compared with plain TP without it. Consider "
                    "--attention-config '{\"sparse_mla_shard_q\": false}'.",
                    what,
                    shardq_loss * 1e6,
                    100 * shardq_loss / statistics.median(on),
                )
            none = off if shardq_loss > 0 else on
            return gain, max(probe_layer_gain_s(nsq, none, 1), 0.0)
        fixed = 0.0
        if det and not already_canonical:
            fixed += max(probe_layer_gain_s(det, times["tp"], 1), 0.0)
        if det and nsq:
            # TP layers of a partial plan lose ShardQ (prefill only).
            fixed += max(probe_layer_gain_s(nsq, det, 1), 0.0)
        return gain, fixed

    g_dec, c_dec = phase(result["step_s"], "decode step")
    g_pf, c_pf = phase(result.get("prefill_s"), "prefill chunk")
    isl, osl = envs.VLLM_TP_REPLICATION_ISL, envs.VLLM_TP_REPLICATION_OSL
    if isl or osl:
        mbt = result.get("mbt") or vllm_config.scheduler_config.max_num_batched_tokens
        chunks = math.ceil(isl / mbt) if isl and result.get("prefill_s") else 0
        # Under speculative decoding a step verifies 1 + k tokens per request
        # (as the probe measured it) and emits 1 + the accepted ones.
        accept = envs.VLLM_TP_REPLICATION_SPEC_ACCEPT
        if result.get("verify_tokens", 1) > 1 and accept <= 0:
            logger.warning(
                "TP replication: speculative decoding without "
                "VLLM_TP_REPLICATION_SPEC_ACCEPT; assuming no draft token accepted."
            )
        steps = osl / (1 + max(accept, 0.0))
        _objective = f"request ({chunks} prefill chunks + {steps:.0f} decode steps)"
    else:
        chunks, steps = 0, 1
        _objective = "decode step (no VLLM_TP_REPLICATION_ISL/OSL)"
    cal.layer_gain_s = chunks * g_pf + steps * g_dec
    cal.fixed_cost_s = chunks * c_pf + steps * c_dec
    logger.info(
        "TP replication probe: per layer %.1f us/decode step, %.1f us/prefill "
        "chunk; fixed %.1f us/decode step, %.1f us/prefill chunk.",
        g_dec * 1e6,
        g_pf * 1e6,
        c_dec * 1e6,
        c_pf * 1e6,
    )


def probe_layer_gain_s(tp: list[float], rep: list[float], layers: int) -> float:
    """Per-layer gain from the probe's rounds; 0 when it is within the noise.

    Noise: 3 robust sigmas (1.4826 x median absolute deviation) of the
    noisier run, so one outlier round cannot veto a real difference.
    """
    import statistics

    def mad(xs: list[float]) -> float:
        m = statistics.median(xs)
        return statistics.median(abs(x - m) for x in xs)

    diff = statistics.median(tp) - statistics.median(rep)
    noise = 3 * 1.4826 * max(mad(tp), mad(rep))
    if abs(diff) <= noise:
        logger.info(
            "TP replication probe: step difference %.1f us is within the noise "
            "(%.1f us); no layer counts as faster replicated.",
            diff * 1e6,
            noise * 1e6,
        )
        return 0.0
    return diff / layers


def _ranges(layers: list[int]) -> str:
    out: list[list[int]] = []
    for i in layers:
        if out and out[-1][1] == i - 1:
            out[-1][1] = i
        else:
            out.append([i, i])
    return ",".join(f"{a}-{b}" if a != b else f"{a}" for a, b in out) or "none"


def agree(cal: Calibration) -> Calibration:
    """Gather every TP rank's calibration and merge, so all ranks solve alike."""
    from vllm.distributed import get_tp_group

    group = get_tp_group()
    gathered: list[Calibration | None] = [None] * group.world_size
    torch.distributed.all_gather_object(gathered, cal, group=group.cpu_group)
    return merge_calibrations(c for c in gathered if c is not None)


def calibrate(ar_sizes: list[int], iters: int = 50) -> Calibration:
    """Measure the TP all-reduce at `ar_sizes` bytes and the HBM bandwidth (and
    the host-to-device bandwidth when KV offload is on)."""
    return Calibration(
        ar_s={s: _time_allreduce(s, iters) for s in ar_sizes},
        hbm_bytes_per_s=_hbm_bandwidth(),
        h2d_bytes_per_s=(
            _h2d_bandwidth() if envs.VLLM_TP_REPLICATION_KV_OFFLOAD_GIB > 0 else 0.0
        ),
    )


def _time_events(fn, reps: int) -> float:
    start, end = (
        torch.cuda.Event(enable_timing=True),
        torch.cuda.Event(enable_timing=True),
    )
    fn()
    torch.accelerator.synchronize()
    start.record()
    for _ in range(reps):
        fn()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) / 1e3 / reps


def _time_allreduce(nbytes: int, iters: int) -> float:
    """Seconds per all-reduce of `nbytes` (bf16), timed in a CUDA graph if possible."""
    from vllm.distributed import get_tp_group
    from vllm.distributed.parallel_state import graph_capture

    tp = get_tp_group()
    device = torch.device("cuda", torch.accelerator.current_device_index())
    x = torch.ones(max(1, nbytes // 2), dtype=torch.bfloat16, device=device)
    for _ in range(5):
        tp.all_reduce(x)
    try:
        graph = torch.cuda.CUDAGraph()
        with graph_capture(device) as ctx, torch.cuda.graph(graph, stream=ctx.stream):
            for _ in range(iters):
                tp.all_reduce(x)
        return _time_events(graph.replay, 5) / iters
    except Exception as e:  # Some communicators cannot be captured here.
        logger.warning("TP replication: AR timed eagerly, graph capture failed: %s", e)
        return _time_events(lambda: tp.all_reduce(x), iters)


def _h2d_bandwidth(nbytes: int = 1 << 28) -> float:
    """Pinned host-to-device copy bandwidth in bytes/s."""
    src = torch.empty(nbytes, dtype=torch.uint8, pin_memory=True)
    dst = torch.empty(nbytes, dtype=torch.uint8, device="cuda")
    return nbytes / _time_events(lambda: dst.copy_(src, non_blocking=True), 10)


def _hbm_bandwidth(nbytes: int = 1 << 28) -> float:
    """Device-to-device copy bandwidth in bytes/s (read plus write)."""
    src = torch.empty(nbytes, dtype=torch.uint8, device="cuda")
    dst = torch.empty_like(src)
    seconds = _time_events(lambda: dst.copy_(src), 10)
    return 2 * nbytes / seconds
