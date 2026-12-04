# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import json
from types import SimpleNamespace

import pytest
import torch

from vllm.model_executor.layers import tp_replication_planner as P
from vllm.model_executor.layers import tp_replication_probe as Q

GiB = 2**30
MiB = 2**20


def _cal(ar_us: float = 50.0, gbps: float = 100000.0) -> P.Calibration:
    return P.Calibration(ar_s={14336: ar_us * 1e-6}, hbm_bytes_per_s=gbps * 1e9)


def _blocks(n: int, extra: int = 500 * MiB) -> list[P.Block]:
    return [P.Block("dsa_attn", i, extra, 14336) for i in range(n)]


def test_solve_fills_budget_with_whole_blocks():
    chosen, saved, used = P.solve(_blocks(10), _cal(), 2 * GiB)
    # 500 MiB each: four fit in 2 GiB, a fifth would not.
    assert len(chosen) == 4
    assert used == 4 * 500 * MiB <= 2 * GiB
    assert saved == pytest.approx(4 * (50e-6 - 500 * MiB / 1e14))


def test_solve_skips_blocks_that_cost_more_than_they_save():
    # 500 MiB read at 1 GB/s is ~0.5 s, more than a 50 us all-reduce.
    chosen, saved, used = P.solve(_blocks(4), _cal(ar_us=50, gbps=1), 100 * GiB)
    assert chosen == frozenset() and saved == 0 and used == 0


def test_solve_prefers_the_better_gain_per_byte():
    blocks = [
        P.Block("a", 0, 1 * GiB, 1),
        P.Block("b", 0, 1 * GiB, 2),
        P.Block("b", 1, 1 * GiB, 2),
    ]
    cal = P.Calibration(ar_s={1: 10e-3, 2: 30e-3}, hbm_bytes_per_s=1e15)
    chosen, _, _ = P.solve(blocks, cal, 2 * GiB)
    assert chosen == {("b", 0), ("b", 1)}


def test_solve_is_deterministic():
    blocks = _blocks(30, extra=300 * MiB)
    first = P.solve(blocks, _cal(), 5 * GiB)
    assert all(
        P.solve(list(reversed(blocks)), _cal(), 5 * GiB) == first for _ in range(3)
    )


def test_merge_keeps_slowest_allreduce_and_lowest_bandwidth():
    merged = P.merge_calibrations(
        [
            P.Calibration({8: 1e-5, 16: 3e-5}, 2e12),
            P.Calibration({8: 2e-5, 16: 1e-5}, 1e12),
        ]
    )
    assert merged.ar_s == {8: 2e-5, 16: 3e-5}
    assert merged.hbm_bytes_per_s == 1e12


def test_parse_spec_and_ranges():
    assert P.parse_spec("dsa_attn:0-3,7; kda:1") == {
        "dsa_attn": {0, 1, 2, 3, 7},
        "kda": {1},
    }
    assert P._ranges([0, 1, 2, 3, 7, 9, 10]) == "0-3,7,9-10"
    assert P._ranges([]) == "none"


@pytest.fixture
def plan_env(monkeypatch):
    monkeypatch.setattr(P, "_plan", {})
    monkeypatch.setattr(P, "_budget_used", 0)

    def set_plan(value: str):
        monkeypatch.setenv("VLLM_TP_REPLICATION_PLAN", value)

    return set_plan


def test_should_replicate_modes(plan_env):
    plan_env("")
    assert P.should_replicate("dsa_attn", 3, legacy=True)
    assert not P.should_replicate("dsa_attn", 3, legacy=False)
    plan_env("dsa_attn:2-4")
    assert P.should_replicate("dsa_attn", 3, legacy=False)
    assert not P.should_replicate("dsa_attn", 5, legacy=True)
    assert not P.should_replicate("kda", 3, legacy=True)


requires_cuda = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="needs a CUDA device"
)


@requires_cuda
def test_calibrate_and_agree_single_rank(dist_init):
    cal = P.calibrate([4096, 1 << 20], iters=10)
    assert set(cal.ar_s) == {4096, 1 << 20}
    assert all(t > 0 for t in cal.ar_s.values())
    assert cal.hbm_bytes_per_s > 1e10
    agreed = P.agree(cal)
    assert agreed.ar_s == cal.ar_s
    assert agreed.hbm_bytes_per_s == cal.hbm_bytes_per_s


@requires_cuda
def test_plan_blocks_auto_single_rank_is_a_noop(dist_init, plan_env, monkeypatch):
    plan_env("auto")
    P.plan_blocks(_blocks(4), None, 612 * 4)
    # TP=1 has nothing to drop.
    assert not P.should_replicate("dsa_attn", 0, legacy=True)


@requires_cuda
def test_memory_budget_from_sessions(monkeypatch):
    monkeypatch.setenv("VLLM_TP_REPLICATION_SESSIONS", "8")
    monkeypatch.setenv("VLLM_TP_REPLICATION_SESSION_TOKENS", "131072")
    monkeypatch.setattr(P, "checkpoint_bytes", lambda mc: 400 * GiB)
    vllm_config = SimpleNamespace(
        cache_config=SimpleNamespace(resolved_gpu_memory_utilization=0.9),
        parallel_config=SimpleNamespace(
            tensor_parallel_size=4, pipeline_parallel_size=1
        ),
        model_config=SimpleNamespace(max_model_len=262144),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=8192),
    )
    total = torch.cuda.get_device_properties(0).total_memory
    budget = P.memory_budget(vllm_config, kv_bytes_per_token=612 * 78)
    kv = 8 * 131072 * 612 * 78
    act = (P.ACT_FIXED_GIB + P.ACT_PER_KTOK_GIB * 8) * GiB
    assert budget == max(int(total * 0.9 - 100 * GiB - kv - act), 0)
    monkeypatch.setenv("VLLM_TP_REPLICATION_SESSIONS", "0")
    monkeypatch.setenv("VLLM_TP_REPLICATION_BUDGET_GIB", "3")
    assert P.memory_budget(vllm_config, 612 * 78) == 3 * GiB


def test_memory_budget_arithmetic(monkeypatch):
    """Same as above without a GPU: fixed device size, budget can go positive."""
    monkeypatch.setenv("VLLM_TP_REPLICATION_SESSIONS", "2")
    monkeypatch.setenv("VLLM_TP_REPLICATION_SESSION_TOKENS", "0")
    monkeypatch.setattr(P, "checkpoint_bytes", lambda mc: 80 * GiB)
    monkeypatch.setattr(torch.accelerator, "current_device_index", lambda: 0)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda d: SimpleNamespace(total_memory=100 * GiB),
    )
    vllm_config = SimpleNamespace(
        cache_config=SimpleNamespace(resolved_gpu_memory_utilization=1.0),
        parallel_config=SimpleNamespace(
            tensor_parallel_size=2, pipeline_parallel_size=1
        ),
        model_config=SimpleNamespace(max_model_len=1 << 20),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=1024),
    )
    # 100 - 40 weights - 2 x 1Mi x 1 KiB = 2 GiB KV - (1.08 + 0.415) activations.
    budget = P.memory_budget(vllm_config, kv_bytes_per_token=1024)
    assert budget == int((100 - 40 - 2 - 1.495) * GiB)
    # Probe-measured weights and reserve replace the estimates.
    budget = P.memory_budget(
        vllm_config, 1024, act_bytes=1 * GiB, weight_bytes=30 * GiB
    )
    assert budget == int((100 - 30 - 2 - 1) * GiB)
    # --kv-cache-memory-bytes fixes the KV instead of the sessions.
    vllm_config.cache_config.kv_cache_memory_bytes = 20 * GiB
    budget = P.memory_budget(
        vllm_config, 1024, act_bytes=1 * GiB, weight_bytes=30 * GiB
    )
    assert budget == int((100 - 30 - 20 - 1) * GiB)


def test_parse_spec_wildcard_and_none(plan_env):
    plan_env(Q.REPLICATE_ALL)
    assert P.should_replicate("dsa_attn", 7, legacy=False)
    assert P.should_replicate("kda", 0, legacy=False)
    P._plan.clear()
    plan_env(Q.REPLICATE_NONE)
    assert not P.should_replicate("dsa_attn", 7, legacy=True)


def test_measured_gain_replaces_the_model():
    cal = _cal(ar_us=1.0)  # the model alone would see no gain
    cal.layer_gain_s = 20e-6
    chosen, saved, _ = P.solve(_blocks(3), cal, 10 * GiB)
    assert len(chosen) == 3 and saved == pytest.approx(60e-6)
    cal.layer_gain_s = -1e-6
    assert P.solve(_blocks(3), cal, 10 * GiB)[0] == frozenset()


def test_merge_probe_fields():
    a = P.Calibration({8: 1e-5}, 1e12, act_peak_bytes=3 * GiB, layer_gain_s=2e-5)
    b = P.Calibration({8: 1e-5}, 1e12)  # a rank whose node only ran headless
    c = P.Calibration({8: 1e-5}, 1e12, act_peak_bytes=4 * GiB, layer_gain_s=1e-5)
    m = P.merge_calibrations([a, b, c])
    assert m.act_peak_bytes == 4 * GiB and m.layer_gain_s == 1e-5
    assert P.merge_calibrations([b]).act_peak_bytes is None


def _vllm_config(**over):
    fields = dict(
        model_config=SimpleNamespace(
            model="m", hf_config=SimpleNamespace(num_hidden_layers=10)
        ),
        parallel_config=SimpleNamespace(
            tensor_parallel_size=2, pipeline_parallel_size=1
        ),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=8192, max_num_seqs=64),
        cache_config=SimpleNamespace(cache_dtype="fp8_ds_mla"),
    )
    fields.update(over)
    return SimpleNamespace(**fields)


def test_apply_probe_result(tmp_path, monkeypatch):
    vc = _vllm_config()
    path = tmp_path / "probe.json"
    path.write_text(
        __import__("json").dumps(
            dict(
                fields=Q.config_fields(vc),
                layers=4,
                decode_bs=8,
                ctx=4096,
                reserve_bytes={"tp": 5 * GiB, "rep": 6 * GiB},
                layer_bytes=[1 * GiB, 1 * GiB, 3 * GiB, 3 * GiB],
                other_weight_bytes=2 * GiB,
                step_s={"tp": [1.0e-3, 1.01e-3, 0.99e-3], "rep": [0.8e-3] * 3},
            )
        )
    )
    monkeypatch.setenv("VLLM_TP_REPLICATION_PROBE_RESULT", str(path))
    cal = _cal()
    P.apply_probe(cal, vc)
    assert cal.act_peak_bytes == 6 * GiB
    # 2 + 1 + 1 + 3 x 8 (layers 2..9 take the last probe layer's size).
    assert cal.tp_weight_bytes == 28 * GiB
    assert cal.layer_gain_s == pytest.approx(0.05e-3)
    # A result taken with another setup is ignored.
    other = _vllm_config(
        parallel_config=SimpleNamespace(
            tensor_parallel_size=4, pipeline_parallel_size=1
        )
    )
    cal = _cal()
    P.apply_probe(cal, other)
    assert cal.act_peak_bytes is None and cal.layer_gain_s is None


def test_probe_bench_args_keep_engine_options_only():
    serve = [
        "zai/GLM", "--tensor-parallel-size", "2", "--nnodes", "2",
        "--master-addr", "10.0.0.1", "--enable-prefix-caching", "--port", "8000",
        "--attention-config", '{"x": 1}', "--compilation-config.mode=3",
        "--speculative-config", '{"method": "mtp", "num_speculative_tokens": 3}',
    ]  # fmt: skip
    assert Q.bench_args(serve) == [
        "--model", "zai/GLM", "--tensor-parallel-size", "2",
        "--attention-config", '{"x": 1}', "--compilation-config.mode=3",
    ]  # fmt: skip
    assert Q.spec_shape(serve) == (3, True)
    dflash = [
        "m",
        "--speculative-config",
        '{"method": "dflash", "num_speculative_tokens": 7}',
    ]
    assert Q.spec_shape(dflash) == (7, False)
    assert Q.spec_shape(["m"]) == (0, False)


def test_probe_gains_count_accepted_draft_tokens(monkeypatch):
    monkeypatch.setenv("VLLM_TP_REPLICATION_ISL", "8192")
    monkeypatch.setenv("VLLM_TP_REPLICATION_OSL", "10")
    monkeypatch.setenv("VLLM_TP_REPLICATION_SPEC_ACCEPT", "1.5")
    monkeypatch.setenv("VLLM_DETERMINISTIC_SPARSE_TOPK", "0")
    cal = _cal()
    P._apply_probe_gains(cal, _probe_result(verify_tokens=4), _vllm_config())
    # 10 tokens in 10 / 2.5 = 4 verify steps.
    assert cal.layer_gain_s == pytest.approx(2 * 0.03 + 4 * 50e-6)


def test_check_after_profile_warns(monkeypatch, caplog):
    monkeypatch.setattr(
        P,
        "_assumed",
        dict(act_bytes=2 * GiB, kv_bytes=10 * GiB, sessions=4, tokens=1000),
    )
    warnings = []
    monkeypatch.setattr(P.logger, "warning", lambda *a: warnings.append(a[0]))
    P.check_after_profile(2 * GiB, 11 * GiB)
    assert warnings == []
    P.check_after_profile(3 * GiB, 9 * GiB)
    assert len(warnings) == 2


def test_probe_gain_inside_noise_is_zero():
    assert P.probe_layer_gain_s([1.0, 1.2, 0.9], [0.95, 1.0, 0.97], 4) == 0.0
    assert P.probe_layer_gain_s([1.0, 1.01], [0.8, 0.81], 4) == pytest.approx(0.05)
    # Replication slower beyond the noise: negative gain, never chosen.
    assert P.probe_layer_gain_s([0.8, 0.81], [1.0, 1.01], 4) < 0


def test_probe_gain_ignores_one_outlier_round():
    # GB300 probe: one 164.9 ms tpdet chunk among ~117 ms vetoed a 32 ms gain.
    tpdet = [0.1172, 0.1175, 0.1169, 0.1649, 0.1173, 0.1171]
    rep = [0.0846, 0.0849, 0.0845, 0.0848, 0.0847, 0.0846]
    assert P.probe_layer_gain_s(tpdet, rep, 8) == pytest.approx(0.0326 / 8, rel=0.02)


def test_probe_arg_parsing():
    args = ["m", "--nnodes", "2", "--master-addr=10.0.0.1", "--node-rank", "1"]
    assert Q._arg(args, "--nnodes") == "2"
    assert Q._arg(args, "--master-addr") == "10.0.0.1"
    assert Q._arg(args, "--port", "x") == "x"
    kv = ["m", "--kv-cache-memory-bytes", "20G", "--seed", "0"]
    assert Q._without(kv, "--kv-cache-memory-bytes") == ["m", "--seed", "0"]
    assert Q._without(
        ["m", "--kv-cache-memory-bytes=1"], "--kv-cache-memory-bytes"
    ) == ["m"]
    with pytest.raises(SystemExit):
        Q.main(["--", *args])


def test_layer_overrides_cut_per_layer_lists(tmp_path):
    cfg = dict(
        num_hidden_layers=6,
        indexer_types=["full", "shared"] * 3,
        hidden_size=64,
        layer_types=["a"] * 5,  # not per layer: left alone
    )
    (tmp_path / "config.json").write_text(__import__("json").dumps(cfg))
    o = Q.layer_overrides([str(tmp_path), "--served-model-name", "glm"], 4)
    assert o == {"num_hidden_layers": 4, "indexer_types": ["full", "shared"] * 2}


def test_checkpoint_bytes_skips_mtp_layers(tmp_path):
    from safetensors.torch import save_file

    save_file(
        {
            "model.layers.0.w": torch.zeros(4, dtype=torch.bfloat16),
            "model.layers.1.w": torch.zeros(8, dtype=torch.bfloat16),
            "model.layers.2.w": torch.zeros(100, dtype=torch.bfloat16),  # MTP
            "model.embed_tokens.weight": torch.zeros(16, dtype=torch.bfloat16),
        },
        str(tmp_path / "model.safetensors"),
    )
    mc = SimpleNamespace(
        model=str(tmp_path),
        revision=None,
        hf_config=SimpleNamespace(num_hidden_layers=2),
    )
    vc = SimpleNamespace(model_config=mc, speculative_config=None)
    assert P.checkpoint_bytes(vc) == 2 * (4 + 8 + 16)
    vc.speculative_config = object()
    assert P.checkpoint_bytes(vc) == 2 * (4 + 8 + 100 + 16)


def test_fixed_cost_vetoes_small_plans():
    cal = _cal()
    cal.layer_gain_s = 10e-6
    cal.fixed_cost_s = 35e-6
    # Three layers save 30 us < 35 us fixed: nothing.
    assert P.solve_with_fixed_cost(_blocks(3), cal, 10 * GiB)[0] == frozenset()
    chosen, saved, _ = P.solve_with_fixed_cost(_blocks(5), cal, 10 * GiB)
    assert len(chosen) == 5 and saved == pytest.approx(15e-6)


def _probe_result(**over):
    r = dict(
        layers=4,
        mbt=4096,
        step_s={"tp": [1.00e-3] * 3, "tpdet": [1.10e-3] * 3, "rep": [0.90e-3] * 3},
        prefill_s={"tp": [0.50] * 3, "tpdet": [0.52] * 3, "rep": [0.40] * 3},
    )
    r.update(over)
    return r


def test_probe_gains_per_decode_step(monkeypatch):
    for k in ("VLLM_TP_REPLICATION_ISL", "VLLM_TP_REPLICATION_OSL"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("VLLM_DETERMINISTIC_SPARSE_TOPK", "0")
    cal = _cal()
    P._apply_probe_gains(cal, _probe_result(), _vllm_config())
    # Per layer (tpdet - rep) / 4 = 50 us; fixed tpdet - tp = 100 us.
    assert cal.layer_gain_s == pytest.approx(50e-6)
    assert cal.fixed_cost_s == pytest.approx(100e-6)


def test_probe_gains_per_request(monkeypatch):
    monkeypatch.setenv("VLLM_TP_REPLICATION_ISL", "8192")
    monkeypatch.setenv("VLLM_TP_REPLICATION_OSL", "10")
    monkeypatch.setenv("VLLM_DETERMINISTIC_SPARSE_TOPK", "0")
    cal = _cal()
    P._apply_probe_gains(cal, _probe_result(), _vllm_config())
    # 2 chunks x (0.52 - 0.40) / 4 + 10 steps x 50 us; fixed 2 x 20 ms + 10 x 100 us.
    assert cal.layer_gain_s == pytest.approx(2 * 0.03 + 10 * 50e-6)
    assert cal.fixed_cost_s == pytest.approx(2 * 0.02 + 10 * 100e-6)


def test_probe_no_fixed_cost_when_canonical_is_forced(monkeypatch):
    for k in ("VLLM_TP_REPLICATION_ISL", "VLLM_TP_REPLICATION_OSL"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("VLLM_DETERMINISTIC_SPARSE_TOPK", "1")
    cal = _cal()
    P._apply_probe_gains(cal, _probe_result(), _vllm_config())
    assert cal.fixed_cost_s == 0.0 and cal.layer_gain_s == pytest.approx(50e-6)


def test_probe_gains_price_shardq_loss(monkeypatch):
    monkeypatch.setenv("VLLM_TP_REPLICATION_ISL", "8192")
    monkeypatch.setenv("VLLM_TP_REPLICATION_OSL", "10")
    monkeypatch.setenv("VLLM_DETERMINISTIC_SPARSE_TOPK", "0")
    r = _probe_result()
    r["step_s"]["tpdet_noshardq"] = [1.10e-3] * 3
    r["prefill_s"]["tpdet_noshardq"] = [0.60] * 3
    cal = _cal()
    P._apply_probe_gains(cal, r, _vllm_config())
    # Prefill: per layer (0.60 - 0.40) / 4; fixed canonical 0.02 + ShardQ 0.08.
    assert cal.layer_gain_s == pytest.approx(2 * 0.05 + 10 * 50e-6)
    assert cal.fixed_cost_s == pytest.approx(2 * 0.10 + 10 * 100e-6)


def test_without_shardq_merges_attention_config():
    out = Q.without_shardq(["m", "--attention-config", '{"backend": "X"}'])
    assert out[-2] == "--attention-config"
    assert json.loads(out[-1]) == {"backend": "X", "sparse_mla_shard_q": False}
    assert Q.without_shardq(["m"])[-1] == '{"sparse_mla_shard_q": false}'
    assert Q.without_shardq(["m", "--attention-config.backend=X"])[-1] == (
        "--attention-config.sparse_mla_shard_q=false"
    )


def test_cut_model_skips_layers_it_does_not_build(tmp_path):
    from safetensors.torch import save_file

    from vllm.model_executor.model_loader.weight_utils import (
        filter_safetensors_files_by_weight_name,
        safetensors_weights_iterator,
    )
    from vllm.models.deepseek_v32.nvidia.model import _beyond_built_layers

    config = SimpleNamespace(num_hidden_layers=2)
    unused = lambda name: _beyond_built_layers(config, name)  # noqa: E731
    assert not unused("model.layers.1.mlp.w")
    assert unused("model.layers.2.mlp.w") and unused("layers.78.eh_proj.weight")
    assert not unused("model.embed_tokens.weight") and not unused("lm_head.weight")

    a, b = str(tmp_path / "a.safetensors"), str(tmp_path / "b.safetensors")
    save_file(
        {"model.layers.0.w": torch.zeros(1), "model.layers.5.w": torch.ones(1)}, a
    )
    save_file(
        {"model.layers.3.w": torch.zeros(1), "model.layers.4.w": torch.ones(1)}, b
    )
    assert filter_safetensors_files_by_weight_name([a, b], unused) == [a]
    names = [
        n
        for n, _ in safetensors_weights_iterator(
            [a], False, None, is_unused_weight=unused
        )
    ]
    assert names == ["model.layers.0.w"]


def test_draft_memory_of_mtp_layers():
    cfg = SimpleNamespace(
        speculative_config=SimpleNamespace(draft_model_config=None),
        model_config=SimpleNamespace(
            model="m", hf_config=SimpleNamespace(num_nextn_predict_layers=1)
        ),
        parallel_config=SimpleNamespace(tensor_parallel_size=2),
    )
    # One MTP layer holds one target layer's KV; its weights are already in
    # the checkpoint estimate.
    assert P.draft_memory(cfg, 700, with_mtp_weights=False) == (0.0, 700)
    assert P.draft_memory(SimpleNamespace(), 700, False) == (0.0, 0)


def test_probe_compares_with_plain_tp_without_shardq_when_it_loses(monkeypatch):
    monkeypatch.setenv("VLLM_TP_REPLICATION_ISL", "8192")
    monkeypatch.setenv("VLLM_TP_REPLICATION_OSL", "0")
    monkeypatch.setenv("VLLM_DETERMINISTIC_SPARSE_TOPK", "0")
    r = _probe_result()
    # Cross-node pair: ShardQ costs 20 ms of a 117 ms chunk.
    r["prefill_s"] = {
        "tp": [0.117] * 3,
        "tp_noshardq": [0.097] * 3,
        "tpdet": [0.118] * 3,
        "tpdet_noshardq": [0.098] * 3,
        "rep": [0.090] * 3,
    }
    r["step_s"]["tp_noshardq"] = r["step_s"]["tp"]
    r["step_s"]["tpdet_noshardq"] = r["step_s"]["tpdet"]
    cal = _cal()
    P._apply_probe_gains(cal, r, _vllm_config())
    # 2 chunks: per layer (0.098 - 0.090) / 4; fixed 0.098 - 0.097, not < 0.
    assert cal.layer_gain_s == pytest.approx(2 * 0.002)
    assert cal.fixed_cost_s == pytest.approx(2 * 0.001)
