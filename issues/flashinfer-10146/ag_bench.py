"""Launch-geometry study for FlashInfer's PCIe IPC all-gather (flashinfer#10146), generalized from
issues/vllm-65359/ag_bench.py to TP2, TP4 and TP8 and to payloads from 8 KB to 4 MB per rank.

All phases share the workspaces, so every rank issues the same collective sequence:
  seed   the policy seed per shape, checked bit for bit against NCCL, then timed; NCCL all_gather_into_tensor is timed
         beside it as context (the list all_gather, vLLM's post copy and the copy alone from the old kit answered
         vllm#65359, not this question, and cost three timings per shape).
  sweep  the tuner's own candidate set per shape: the seed, then every launchable grid config of every variant, plus
         the copy engine where it is admitted. Each config is checked bit for bit on every rank, then timed.
  tune   FlashInfer's tuner on exactly the measured shapes.
  tuned  the tuner's winners, checked and timed.
Every timing is wall time per call with the call count sized to about 0.5 s within 20 to 300 calls, the old kit's
sweep timing, so seed, sweep and tuned rows compare directly. The sweep uses two private names (_TUNING_SPEC,
candidate_configs), unchanged from 0.7.3 through 0.7.6, so it enumerates exactly what tune() would.
Rank 0 appends one JSON object per row to <out>/<arm>.jsonl and flushes each, so a hang keeps every row before it.
Usage: torchrun --standalone --nproc_per_node=<2|4|8> ag_bench.py --arm <name> --links <PIX+SYS...> --out <dir>
       [--phases seed,sweep,tune,tuned]
"""

import argparse
import faulthandler
import json
import os
import time
from importlib.metadata import PackageNotFoundError, version

import torch
import torch.distributed as dist

# Hidden 4096 spans 8 KB to 4 MB per rank; 256 and 5120 at 18/144/288 rows are Lei-010's shapes from vllm#65359, so
# the TP8 arms rerun the 2026-11-25 points. Each group gets its own workspace whose tune_batches are exactly its row
# counts: one workspace over all ten row counts would also tune 17 shapes no other phase measures, about 90 s per TP8
# arm, which the run's window does not have.
GROUPS = (
    ((4096,), (1, 4, 16, 64, 128, 256, 512)),
    ((256, 5120), (18, 144, 288)),
)
SHAPES = tuple((hidden, rows) for hiddens, batches in GROUPS for hidden in hiddens for rows in batches)
# Lei's bench size, kept so the TP8 rows differ from 2026-11-25's only in the FlashInfer build. It bounds the per-rank
# input, so one value covers every world size.
MAX_NUMEL = 8 * 1024 * 1024
assert MAX_NUMEL >= max(hidden * rows for hidden, rows in SHAPES)
DTYPE = torch.bfloat16
# A step that runs longer is hung: every rank dumps its stack and exits. The longest healthy step, one TP4 sweep shape
# of about 100 configs, is estimated at 70-120 s, and the arm limits in setup.sh start at 420 s.
STEP_LIMIT_S = 300


def bench(fn, iters, warmup):
    """Lei's timing: wall time per call on this rank, in us."""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / iters * 1e6


def across_ranks(value, op):
    t = torch.tensor([value], dtype=torch.float64, device="cuda")
    dist.all_reduce(t, op=op)
    return t.item()


def timed(fn):
    """Rank 0's time (what Lei's table prints) and the slowest rank's (what FlashInfer's tuner ranks by). Small-block
    configs at 4 MB can take tens of ms per call, so the call count is sized to about 0.5 s; every rank must issue the
    same number of collectives, so the count comes from the slowest rank's probe."""
    for _ in range(5):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(5):
        fn()
    torch.cuda.synchronize()
    per_call_s = across_ranks((time.perf_counter() - t0) / 5, dist.ReduceOp.MAX)
    iters = max(20, min(300, int(0.5 / per_call_s)))
    us = bench(fn, iters=iters, warmup=iters // 5)
    return {"rank0": round(us, 2), "slowest": round(across_ranks(us, dist.ReduceOp.MAX), 2), "iters": iters}


def describe(config):
    return [config.variant.name, config.blocks, config.threads]


def installed(pkg):
    try:
        return version(pkg)
    except PackageNotFoundError:
        return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", required=True)
    parser.add_argument("--links", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--phases", default="seed,sweep,tune,tuned")
    args = parser.parse_args()
    phases = args.phases.split(",")

    rank = int(os.environ["RANK"])
    local = int(os.environ["LOCAL_RANK"])
    ws = int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(local)
    # Ranks must hold different shards, or a config that puts one rank's shard in another's slot still matches NCCL;
    # a seed per rank guarantees that whatever torch does when nothing seeds a device.
    torch.manual_seed(rank)
    dist.init_process_group("nccl", rank=rank, world_size=ws)
    dev = torch.device("cuda", local)

    stacks = open(os.path.join(args.out, f"{args.arm}.rank{rank}.stacks"), "w")
    faulthandler.enable(file=stacks)
    rows_file = open(os.path.join(args.out, f"{args.arm}.jsonl"), "a") if rank == 0 else None
    fi_version = installed("flashinfer-python")

    def step(name, limit_s=STEP_LIMIT_S):
        faulthandler.cancel_dump_traceback_later()
        faulthandler.dump_traceback_later(limit_s, exit=True, file=stacks)
        if rank == 0:
            print(f"{time.strftime('%H:%M:%S')} {name}", flush=True)

    def write(**row):
        if rows_file is not None:
            rows_file.write(json.dumps({"arm": args.arm, "flashinfer": fi_version, **row}) + "\n")
            rows_file.flush()

    import flashinfer.comm as fc
    from flashinfer.comm.pcie_ipc_collectives._ag_rs_tuning import candidate_configs
    from flashinfer.comm.pcie_ipc_collectives.all_gather import _TUNING_SPEC

    step("workspace")
    workspaces = []
    for index, (_, batches) in enumerate(GROUPS):
        # The tuner loads this file when the workspace is built, so a leftover from an earlier attempt would turn the
        # seed phase into a tuned one.
        tune_cache = os.path.join(args.out, f"{args.arm}.tune{index}.json")
        if rank == 0 and os.path.exists(tune_cache):
            os.remove(tune_cache)
        dist.barrier()
        ag = fc.PcieIpcAllGatherWorkspace(
            group=None, max_numel=MAX_NUMEL, dtype=DTYPE, tune_batches=batches, tune_cache=tune_cache
        )
        ag.rebind_stream()
        workspaces.append(ag)
    workspace_for = {hidden: ag for (hiddens, _), ag in zip(GROUPS, workspaces) for hidden in hiddens}
    ag = workspaces[0]
    write(
        phase="topology",
        world_size=ws,
        links=args.links,
        ordered_4plus4=ag.ordered_4plus4,
        reason=ag.ordered_4plus4_reason,
        fingerprint=ag.placement_fingerprint,
        max_blocks=ag.max_blocks,
        max_numel=MAX_NUMEL,
        groups=[[list(hiddens), list(batches)] for hiddens, batches in GROUPS],
        cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
        nccl_env={k: v for k, v in os.environ.items() if k.startswith("NCCL_")},
        device=torch.cuda.get_device_name(local),
        torch=torch.__version__,
        nccl=".".join(map(str, torch.cuda.nccl.version())),
        flashinfer_jit_cache=installed("flashinfer-jit-cache"),
        flashinfer_jit_cache_sm120f=installed("flashinfer-jit-cache-sm120f"),
        flashinfer_cubin=installed("flashinfer-cubin"),
    )
    if rank == 0:
        print(f"[topology] ws={ws} links={args.links} ordered_4plus4={ag.ordered_4plus4} "
              f"reason={ag.ordered_4plus4_reason!r} fingerprint={ag.placement_fingerprint} FlashInfer {fi_version}",
              flush=True)

    def shape(hidden, rows):
        return workspace_for[hidden], torch.randn(rows, hidden, dtype=DTYPE, device=dev)

    def matches_everywhere(ag, flat, config=None):
        """Bit-exact against NCCL on every rank, on an input no earlier call used. The kernels copy the output out of
        two staging slots that peers push into, and every timed call at a shape repeats one input, so a config whose
        push or barrier missed part of a shard would still copy out an earlier call's identical bytes. The output
        starts as NaN, as in the tuner's own check, so a config that leaves part of it unwritten fails too; a config
        that raises on any rank fails on all of them."""
        fresh = torch.randn_like(flat)
        ref = torch.empty((flat.shape[0] * ws, flat.shape[1]), dtype=DTYPE, device=dev)
        dist.all_gather_into_tensor(ref, fresh)
        out = torch.full_like(ref, float("nan"))
        try:
            ag.all_gather(fresh, out=out, config=config)
            failed = int(not torch.equal(out, ref))
        except Exception:  # noqa: BLE001 - one rank raising must not desync the others
            failed = 1
        return across_ranks(failed, dist.ReduceOp.MAX) == 0

    def point(hidden, rows, flat, ag):
        return {"hidden": hidden, "rows": rows, "payload_bytes": flat.numel() * flat.element_size(),
                "seed_config": describe(ag.launch_config(flat))}

    if "seed" in phases:
        for hidden, rows in SHAPES:
            step(f"seed {hidden}x{rows}")
            ag, flat = shape(hidden, rows)
            config = ag.tuned_launch_config(flat)
            ok = matches_everywhere(ag, flat)
            nccl_out = torch.empty((rows * ws, hidden), dtype=DTYPE, device=dev)
            times = {"fi": timed(lambda: ag.all_gather(flat)),
                     "nccl_into": timed(lambda: dist.all_gather_into_tensor(nccl_out, flat))}
            write(phase="seed", **point(hidden, rows, flat, ag), config=describe(config), fi_matches_nccl=ok, us=times)
            if rank == 0:
                print(f"seed {hidden:5d} x {rows:3d} {flat.numel() * flat.element_size() / 1024:7.0f} KB | "
                      f"FI {times['fi']['rank0']:8.1f} us {describe(config)} | "
                      f"NCCL into {times['nccl_into']['rank0']:8.1f} us | match={ok}", flush=True)
            dist.barrier()

    if "sweep" in phases:
        for hidden, rows in SHAPES:
            step(f"sweep {hidden}x{rows}")
            ag, flat = shape(hidden, rows)
            seed = ag.launch_config(flat)
            # tune() measures the seed first and then every other candidate; the seed's block count is often not on
            # the candidate grid (9, 18, 36 and 45 blocks at Lei's shapes), so without it the sweep misses the seed.
            configs = (seed,) + tuple(
                config
                for config in candidate_configs(
                    _TUNING_SPEC,
                    world_size=ws,
                    shard_numel=flat.numel(),
                    element_size=flat.element_size(),
                    max_blocks=ag.max_blocks,
                    ordered_4plus4=ag.ordered_4plus4,
                )
                if config != seed
            )
            for config in configs:
                ok = matches_everywhere(ag, flat, config)
                times = timed(lambda: ag.all_gather(flat, config=config)) if ok else None
                write(phase="sweep", **point(hidden, rows, flat, ag), config=describe(config), seed=config == seed,
                      fi_matches_nccl=ok, us=times)
            if rank == 0:
                print(f"sweep {hidden}x{rows}: {len(configs)} configs", flush=True)
            dist.barrier()

    if "tune" in phases:
        for (hiddens, batches), ag in zip(GROUPS, workspaces):
            step(f"tune {hiddens} x {batches}")
            start = time.perf_counter()
            winners = ag.tune(hiddens)
            write(phase="tune", hiddens=list(hiddens), batches=list(batches),
                  seconds=round(time.perf_counter() - start, 1),
                  winners={f"{hidden}x{batch}": describe(config) for (hidden, batch), config in winners.items()})

    if "tuned" in phases:
        for hidden, rows in SHAPES:
            step(f"tuned {hidden}x{rows}")
            ag, flat = shape(hidden, rows)
            config = ag.tuned_launch_config(flat)
            ok = matches_everywhere(ag, flat)
            times = {"fi": timed(lambda: ag.all_gather(flat))}
            write(phase="tuned", **point(hidden, rows, flat, ag), config=describe(config), fi_matches_nccl=ok,
                  us=times)
            if rank == 0:
                print(f"tuned {hidden:5d} x {rows:3d} | FI {times['fi']['rank0']:8.1f} us {describe(config)} "
                      f"| match={ok}", flush=True)
            dist.barrier()

    # Every row is on disk by now. NCCL teardown has hung on this image family before (issues/pcie-tp8-allreduce:
    # destroy_process_group sat until the outer limit), so it gets a short limit instead of a step's.
    step("teardown", limit_s=90)
    for ag in workspaces:
        ag.destroy()
    dist.destroy_process_group()
    faulthandler.cancel_dump_traceback_later()


if __name__ == "__main__":
    main()
