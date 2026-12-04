# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Startup probe for the TP replication planner.

A small copy of the server (the same `vllm serve` arguments, dummy weights,
`--layers` decoder layers, no drafter) is measured in five variants: plain TP,
with and without ShardQ (which replication turns off); plain TP with the
canonical sparse top-k that replication forces, with and without ShardQ; every
replicable block replicated. The planner gets:

- memory, from one server start each of plain TP and all replicated: the
  reserve besides weights and KV (activations, CUDA graphs, non-torch) and the
  plain-TP weights per decoder layer;
- time, from `vllm bench forward` (exact batches through the real model runner,
  timed on the GPU as CUDA graphs, synthetic MoE routing): one decode step at
  the planned batch and context, verifying 1 + k tokens per request under
  speculative decoding, and one prefill chunk (max_num_batched_tokens new
  tokens on ctx/2 computed ones). The fixed cost of any replication and the
  time saved per replicated layer follow from the differences.

Usage (each node of a multi-node server runs it with the same arguments; the head
measures, the others add --headless):

    python -m vllm.model_executor.layers.tp_replication_probe -- <vllm serve args>

The result is a JSON file; the server reads it from VLLM_TP_REPLICATION_PROBE_RESULT.
`vllm serve` runs the probe itself under VLLM_TP_REPLICATION_PROBE=1 (single node).
"""

import argparse
import glob
import hashlib
import json
import os
import socket
import statistics
import subprocess
import sys
import tempfile
import time

import vllm.envs as envs
from vllm.logger import init_logger

logger = init_logger(__name__)

# Every block of every kind replicated, in every layer.
REPLICATE_ALL = "*:0-1000000"
REPLICATE_NONE = "none"


def default_result_path(serve_args: list[str]) -> str:
    """Per-configuration result path, so a restart with the same args reuses it."""
    digest = hashlib.sha256(json.dumps(serve_args).encode()).hexdigest()[:16]
    return os.path.join(envs.VLLM_CACHE_ROOT, "tp_replication", f"{digest}.json")


def config_fields(vllm_config) -> dict:
    """Settings a probe result must match to be reused (layers and weights aside)."""
    mc, pc = vllm_config.model_config, vllm_config.parallel_config
    return dict(
        model=str(mc.model),
        tp=pc.tensor_parallel_size,
        pp=pc.pipeline_parallel_size,
        max_num_batched_tokens=vllm_config.scheduler_config.max_num_batched_tokens,
        max_num_seqs=vllm_config.scheduler_config.max_num_seqs,
        kv_cache_dtype=str(vllm_config.cache_config.cache_dtype),
    )


def record_after_profile(worker, reserve_bytes: int) -> None:
    """In a probe server, write this rank's memory: the reserve besides weights
    and KV, and the weights split into decoder layers and the rest."""
    out = os.environ.get("VLLM_TP_REPLICATION_PROBE_OUT")
    if not out:
        return
    import torch.nn as nn

    model = worker.get_model()
    layers = next(
        (m for n, m in model.named_modules() if n.endswith("layers")
         and isinstance(m, nn.ModuleList)),
        nn.ModuleList(),
    )  # fmt: skip
    layer_bytes = [
        sum(p.numel() * p.element_size() for p in layer.parameters())
        for layer in layers
    ]
    weights = int(worker.model_runner.model_memory_usage)
    with open(f"{out}.rank{worker.rank}.json", "w") as f:
        json.dump(
            dict(
                fields=config_fields(worker.vllm_config),
                reserve_bytes=int(reserve_bytes),
                layer_bytes=layer_bytes,
                other_weight_bytes=weights - sum(layer_bytes),
            ),
            f,
        )


def load_result(vllm_config) -> dict | None:
    """The probe result named by VLLM_TP_REPLICATION_PROBE_RESULT, if it matches."""
    path = envs.VLLM_TP_REPLICATION_PROBE_RESULT
    if not path or not os.path.exists(path):
        return None
    with open(path) as f:
        result = json.load(f)
    if result.get("fields") != config_fields(vllm_config):
        logger.warning(
            "TP replication probe result %s was taken with %s, this server runs %s; "
            "ignored.",
            path,
            result.get("fields"),
            config_fields(vllm_config),
        )
        return None
    return result


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _wait_healthy(proc: subprocess.Popen, url: str, timeout_s: float) -> None:
    import requests

    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"probe server exited with {proc.returncode}")
        try:
            if requests.get(f"{url}/health", timeout=2).status_code == 200:
                return
        except requests.RequestException:
            pass
        time.sleep(2)
    raise TimeoutError("probe server did not become healthy")


def _arg(serve_args: list[str], name: str, default: str | None = None) -> str | None:
    for i, a in enumerate(serve_args):
        if a == name and i + 1 < len(serve_args):
            return serve_args[i + 1]
        if a.startswith(name + "="):
            return a.split("=", 1)[1]
    return default


def _follow_head(proc: subprocess.Popen, head_url: str, timeout_s: float) -> None:
    """Headless node: stop the local server once the head's server has gone.

    A headless server need not exit on its own when the head shuts down.
    """
    import requests

    deadline = time.monotonic() + timeout_s
    seen_up, misses = False, 0
    while proc.poll() is None:
        try:
            up = requests.get(f"{head_url}/health", timeout=2).status_code == 200
        except requests.RequestException:
            up = False
        seen_up |= up
        misses = 0 if up else misses + 1
        if (seen_up and misses >= 3) or (not seen_up and time.monotonic() > deadline):
            return
        time.sleep(5)


def _without(serve_args: list[str], name: str) -> list[str]:
    """`serve_args` without `name` and its value."""
    out, skip = [], False
    for a in serve_args:
        if skip:
            skip = False
        elif a == name:
            skip = True
        elif not a.startswith(name + "="):
            out.append(a)
    return out


def without_shardq(serve_args: list[str]) -> list[str]:
    """`serve_args` with sparse_mla_shard_q off, merged into --attention-config."""
    name = "--attention-config"
    if any(a.startswith(name + ".") for a in serve_args):
        return [*serve_args, f"{name}.sparse_mla_shard_q=false"]
    cfg = json.loads(_arg(serve_args, name) or "{}")
    cfg["sparse_mla_shard_q"] = False
    return [*_without(serve_args, name), name, json.dumps(cfg)]


def layer_overrides(serve_args: list[str], layers: int) -> dict:
    """hf_overrides that cut the model to `layers` decoder layers, per-layer
    config lists (e.g. GLM-5.3's indexer_types) included."""
    from vllm.transformers_utils.repo_utils import get_hf_file_to_dict

    path = _arg(serve_args, "--model") or next(
        a for a in serve_args if not a.startswith("-")
    )
    config = get_hf_file_to_dict("config.json", path, _arg(serve_args, "--revision"))
    n = (config or {}).get("num_hidden_layers")
    overrides: dict = {"num_hidden_layers": layers}
    for key, value in (config or {}).items():
        if isinstance(value, list) and n and len(value) == n:
            overrides[key] = value[:layers]
    return overrides


def _variant_env(variant: str, layers: int, out: str = "") -> dict:
    return dict(
        os.environ,
        # Decoder layers only: the "auto" plan never replicates MTP layers.
        VLLM_TP_REPLICATION_PLAN=(
            f"*:0-{layers - 1}" if variant == "rep" else REPLICATE_NONE
        ),
        # "tpdet" is plain TP paying the canonical sparse top-k that any
        # replication turns on process-wide; "*_noshardq" runs without ShardQ,
        # which any replication turns off. "rep" gets both by itself.
        VLLM_DETERMINISTIC_SPARSE_TOPK="1" if variant.startswith("tpdet") else "0",
        VLLM_TP_REPLICATION_PROBE="0",
        VLLM_TP_REPLICATION_PROBE_OUT=out,
        VLLM_TRITON_SYNC_AUTOTUNE_TP="1",
    )


def _variant_args(variant: str, serve_args: list[str]) -> list[str]:
    # Drafts are left out: the planner adds their memory and reads the verify
    # shape from the speculative config (see spec_shape).
    args = _without(serve_args, "--speculative-config")
    return without_shardq(args) if variant.endswith("_noshardq") else args


def run_variant(
    variant: str, serve_args: list[str], a: argparse.Namespace, workdir: str
) -> dict:
    """Start one probe server for its memory: reserve and weights per rank."""
    os.makedirs(workdir, exist_ok=True)
    port = a.port or _free_port()
    multi_node = int(_arg(serve_args, "--nnodes", "1") or 1) > 1
    out = os.path.join(workdir, variant)
    # A fixed KV size skips the memory profiling the probe reports.
    probe_args = _without(_variant_args(variant, serve_args), "--kv-cache-memory-bytes")
    cmd = [
        sys.executable, "-m", "vllm.entrypoints.cli.main", "serve", *probe_args,
        "--load-format", "dummy",
        "--hf-overrides", json.dumps(layer_overrides(serve_args, a.layers)),
        "--host", "0.0.0.0" if multi_node else "127.0.0.1", "--port", str(port),
    ]  # fmt: skip
    if a.headless and "--headless" not in serve_args:
        cmd.append("--headless")
    logger.info("TP replication probe (%s): %s", variant, " ".join(cmd))
    proc = subprocess.Popen(cmd, env=_variant_env(variant, a.layers, out))
    try:
        if a.headless:
            head = _arg(serve_args, "--master-addr")
            _follow_head(proc, f"http://{head}:{port}", a.timeout)
        else:
            _wait_healthy(proc, f"http://127.0.0.1:{port}", a.timeout)
    finally:
        if proc.poll() is None:
            proc.terminate()
            proc.wait(timeout=120)
    ranks = _local_ranks(out)
    if not ranks:
        raise RuntimeError(f"probe server ({variant}) reported no profile run")
    return dict(ranks=ranks)


def _size(serve_args: list[str], name: str, short: str) -> int:
    return int(_arg(serve_args, name) or _arg(serve_args, short) or 1)


# Drafters that read hidden states of target layers a cut model lacks.
_AUX_HIDDEN_METHODS = ("eagle3", "dflash", "dspark", "extract_hidden_states")
# Options of `vllm serve` that `vllm bench forward` must not get.
_SERVER_ONLY = (
    "--nnodes", "--node-rank", "--master-addr", "--master-port", "--headless",
    "--load-format", "--enable-prefix-caching", "--no-enable-prefix-caching",
    "--kv-cache-memory-bytes", "--hf-overrides", "--speculative-config",
)  # fmt: skip


def spec_shape(serve_args: list[str]) -> tuple[int, bool]:
    """(draft tokens per verify step, whether the bench can keep the drafter's
    config to run real verify rows) from --speculative-config."""
    raw = _arg(serve_args, "--speculative-config")
    if not raw:
        return 0, False
    cfg = json.loads(raw)
    k = int(cfg.get("num_speculative_tokens") or 0)
    return k, cfg.get("method") not in _AUX_HIDDEN_METHODS


def bench_args(serve_args: list[str]) -> list[str]:
    """The engine options of `serve_args` (no positional model, no server-only
    options), as `vllm bench forward` takes them."""
    from vllm.engine.arg_utils import EngineArgs
    from vllm.utils.argparse_utils import FlexibleArgumentParser

    parser = FlexibleArgumentParser()
    EngineArgs.add_cli_args(parser)
    actions = parser._option_string_actions
    model = _arg(serve_args, "--model") or next(
        x for x in serve_args if not x.startswith("-")
    )
    out, i = ["--model", model], 0
    while i < len(serve_args):
        x = serve_args[i]
        if not x.startswith("-"):
            i += 1  # The positional model.
            continue
        name = x.split("=", 1)[0]
        base = name.split(".", 1)[0]
        action = actions.get(base)
        # One value follows unless given with "=" or the option is a flag.
        n = 0 if "=" in x or (action is not None and action.nargs == 0) else 1
        if action is not None and base not in _SERVER_ONLY and name != "--model":
            out += serve_args[i : i + 1 + n]
        i += 1 + n
    return out


def run_bench(
    variant: str, serve_args: list[str], a: argparse.Namespace, workdir: str
) -> dict | None:
    """Time one decode step and one prefill chunk with `vllm bench forward`.

    Exact batches through the real model runner, timed on the GPU as CUDA
    graphs, with synthetic MoE routing (the dummy weights route degenerately).
    Returns per-sample medians in seconds; None on a non-head node.
    """
    os.makedirs(workdir, exist_ok=True)
    out = os.path.join(workdir, f"{variant}.bench.json")
    k, real_verify = spec_shape(serve_args)
    bs, ctx = a.decode_bs, a.ctx
    if real_verify and k:
        decode = f"decode={bs}*{1 + k}@{ctx}:{k}"
        spec = ["--speculative-config", str(_arg(serve_args, "--speculative-config"))]
    else:
        # No drafter, or one the cut model can't run: as many 1-token rows.
        decode = f"decode={bs * (1 + k)}*1@{ctx}"
        spec = []
    mbt = a.mbt
    prefill = f"prefill={mbt}@{ctx // 2 + mbt}c"
    nnodes = int(_arg(serve_args, "--nnodes", "1") or 1)
    world = _size(serve_args, "--tensor-parallel-size", "-tp") * _size(
        serve_args, "--pipeline-parallel-size", "-pp"
    )
    cmd = [
        sys.executable, "-m", "torch.distributed.run",
        "--nnodes", str(nnodes),
        "--node-rank", _arg(serve_args, "--node-rank", "0") or "0",
        "--nproc-per-node", str(world // nnodes),
        "--master-addr", _arg(serve_args, "--master-addr", "127.0.0.1") or "127.0.0.1",
        "--master-port", str(a.port or _free_port()),
        "-m", "vllm.entrypoints.cli.main", "bench", "forward",
        *bench_args(_variant_args(variant, serve_args)), *spec,
        "--hf-overrides", json.dumps(layer_overrides(serve_args, a.layers)),
        "--case", decode, "--case", prefill,
        "--exclude-drafter", "--kv-len-jitter", "0",
        "--samples", str(a.rounds), "--output-json", out,
    ]  # fmt: skip
    logger.info("TP replication probe bench (%s): %s", variant, " ".join(cmd))
    subprocess.run(cmd, env=_variant_env(variant, a.layers), check=True)
    if a.headless:
        return None
    with open(out) as f:
        cases = {c["case"]: c for c in json.load(f)}

    def per_sample_s(case: str) -> list[float]:
        us = cases[case]["ranks"][0]["latency_us"]["samples_us"]
        n = len(us) // a.rounds
        return [
            statistics.median(us[i * n : (i + 1) * n]) / 1e6 for i in range(a.rounds)
        ]

    return dict(step_s=per_sample_s("decode"), prefill_s=per_sample_s("prefill"))


def _local_ranks(out: str) -> list[dict]:
    ranks = []
    for path in sorted(glob.glob(f"{out}.rank*.json")):
        with open(path) as f:
            ranks.append(json.load(f))
    return ranks


def main(argv: list[str] | None = None) -> str:
    argv = sys.argv[1:] if argv is None else argv
    if "--" not in argv:
        raise SystemExit("usage: ... tp_replication_probe [options] -- <serve args>")
    split = argv.index("--")
    serve_args = argv[split + 1 :]
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--layers", type=int, default=8, help="decoder layers to build")
    p.add_argument("--decode-bs", type=int, default=envs.VLLM_TP_REPLICATION_DECODE_BS)
    p.add_argument(
        "--ctx",
        type=int,
        default=envs.VLLM_TP_REPLICATION_SESSION_TOKENS or 2048,
        help="context tokens of each decoding request",
    )
    p.add_argument("--rounds", type=int, default=5, help="timed samples per bench")
    p.add_argument("--starts", type=int, default=2, help="bench runs per variant")
    p.add_argument("--timeout", type=float, default=3600, help="server startup (s)")
    p.add_argument("--headless", action="store_true", help="non-head node")
    p.add_argument(
        "--port",
        type=int,
        default=0,
        help="probe server port; multi-node: required, the same on every node",
    )
    p.add_argument("--output", default=None, help="result JSON path")
    a = p.parse_args(argv[:split])
    a.headless |= "--headless" in serve_args
    if int(_arg(serve_args, "--nnodes", "1") or 1) > 1 and not a.port:
        raise SystemExit("multi-node probe: pass the same --port on every node")
    output = a.output or default_result_path(serve_args)

    variants = ("tp", "tp_noshardq", "tpdet", "tpdet_noshardq", "rep")
    k, real_verify = spec_shape(serve_args)
    with tempfile.TemporaryDirectory() as workdir:
        # Memory: one server start each for plain TP and all replicated.
        mem = {
            v: run_variant(v, serve_args, a, os.path.join(workdir, v))
            for v in ("tp", "rep")
        }
        tp_ranks = mem["tp"]["ranks"]
        fields = tp_ranks[0]["fields"]
        a.mbt = fields["max_num_batched_tokens"]
        max_len = int(_arg(serve_args, "--max-model-len", "0") or 0)
        if max_len:
            a.mbt = min(a.mbt, max_len - a.ctx // 2 - 1)
        # Timing: runs alternate between variants, so that run-to-run offsets
        # show up in the spread instead of in the difference.
        runs: dict[str, list] = {v: [] for v in variants}
        for i in range(a.starts):
            for v in variants:
                runs[v].append(
                    run_bench(v, serve_args, a, os.path.join(workdir, f"bench{i}"))
                )
    result = dict(
        fields=fields,
        layers=a.layers,
        decode_bs=a.decode_bs,
        ctx=a.ctx,
        starts=a.starts,
        # Tokens each request verifies per decode step (1 + draft tokens), and
        # whether they ran as real verify rows or as as many 1-token requests.
        verify_tokens=1 + k,
        real_verify=bool(k and real_verify),
        reserve_bytes={
            v: max(r["reserve_bytes"] for r in m["ranks"]) for v, m in mem.items()
        },
        # Plain-TP weights of this node's ranks: per decoder layer, and the rest.
        layer_bytes=[
            max(r["layer_bytes"][i] for r in tp_ranks)
            for i in range(len(tp_ranks[0]["layer_bytes"]))
        ],
        other_weight_bytes=max(r["other_weight_bytes"] for r in tp_ranks),
        # Every timed sample of every run; None on headless nodes.
        step_s={
            v: None if a.headless else [t for r in rs for t in r["step_s"]]
            for v, rs in runs.items()
        },
        prefill_s={
            v: None if a.headless else [t for r in rs for t in r["prefill_s"]]
            for v, rs in runs.items()
        },
        mbt=a.mbt,
    )
    os.makedirs(os.path.dirname(os.path.abspath(output)), exist_ok=True)
    with open(output, "w") as f:
        json.dump(result, f, indent=1)
    logger.info("TP replication probe: %s -> %s", result, output)
    return output


if __name__ == "__main__":
    main()
