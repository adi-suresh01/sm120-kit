"""Tables from ag_bench.py's rows, one section per arm. Per shape: the policy seed against the best recursive-doubling
geometry and the best config of any variant, the block counts within 10% of each grid variant's best, NCCL, and the
tuner's pick. Then RD time against block count at every shape, for H2. Times are rank 0's, as Lei-010's are.
Usage: summarize.py <results dir>   (prints to stdout)
"""

import json
import sys
from collections import defaultdict
from pathlib import Path

ARMS = ("tp8-ordered", "tp8-interleaved", "tp4-socket", "tp4-split", "tp2-pix", "tp2-sys", "tp2-node")
GRID_VARIANTS = ("RECURSIVE_DOUBLING", "FLAT_PUSH")
SHORT = {"RECURSIVE_DOUBLING": "RD", "FLAT_PUSH": "FP", "COPY_ENGINE": "CE"}
NEAR = 1.10
ELEMENT_BYTES = 2  # ag_bench.py runs bf16 only


def name(config):
    return f"{SHORT[config[0]]} {config[1]}x{config[2]}"


def near_blocks(rows, best):
    return ",".join(map(str, sorted({row["config"][1] for row in rows if row["us"]["rank0"] <= NEAR * best})))


out = Path(sys.argv[1])
rows = defaultdict(list)
for path in sorted(out.glob("*.jsonl")):
    for line in path.read_text().splitlines():
        if line.strip():
            row = json.loads(line)
            # The harness writes its own .jsonl files (events, verdicts) beside the bench's.
            if "arm" in row and "phase" in row:
                rows[row["arm"]].append(row)
arms = [arm for arm in ARMS if arm in rows] + sorted(arm for arm in rows if arm not in ARMS)

runs = out / "runs.tsv"
if runs.exists():
    print("## Runs (rc 0 = finished; 124/137 = time limit; skipped = deadline; missing = no such GPU set)\n")
    print(runs.read_text())
gpu_sets = out / "gpu_sets.txt"
if gpu_sets.exists():
    print("## GPU sets\n")
    print(gpu_sets.read_text())

for arm in arms:
    print(f"## {arm}\n")
    by_phase = defaultdict(list)
    for row in rows[arm]:
        by_phase[row["phase"]].append(row)
    for row in by_phase["topology"]:
        print(f"ws {row.get('world_size', '?')}, links {row.get('links', '?')}, CUDA_VISIBLE_DEVICES="
              f"{row['cuda_visible_devices']}, ordered_4plus4={row['ordered_4plus4']} ({row['reason']}), fingerprint "
              f"{row['fingerprint']}, max_blocks {row['max_blocks']}")
        print(f"{row['device']}, torch {row['torch']}, NCCL {row['nccl']}, FlashInfer {row['flashinfer']}, jit-cache "
              f"{row.get('flashinfer_jit_cache', '?')}\n")

    # A rerun appends to the same file, so the last row per shape and config is the one shown.
    seed = {(row["hidden"], row["rows"]): row for row in by_phase["seed"]}
    tuned = {(row["hidden"], row["rows"]): row for row in by_phase["tuned"]}
    sweep = defaultdict(dict)
    for row in by_phase["sweep"]:
        sweep[row["hidden"], row["rows"]][tuple(row["config"])] = row
    shapes = sorted(set(seed) | set(sweep) | set(tuned), key=lambda shape: (shape[0] * shape[1], shape[0]))
    variants = [v for v in GRID_VARIANTS if any(c[0] == v for configs in sweep.values() for c in configs)]

    header = ["shape", "KB/rank", "seed", "seed us"]
    for variant in variants:
        header += [f"best {SHORT[variant]}", f"{SHORT[variant]} blocks <={NEAR}x"]
    header += ["best", "seed/RD", "seed/best", "NCCL into", "tuned", "tuned us", "mismatches"]
    print("* seed us from the seed phase: the sweep did not time the seed geometry\n")
    print("| " + " | ".join(header) + " |")
    print("|" + "---|" * len(header))
    for hidden, n_rows in shapes:
        configs = sweep.get((hidden, n_rows), {})
        timed = [row for row in configs.values() if row["us"]]
        seed_row = seed.get((hidden, n_rows))
        seed_config = seed_row["config"] if seed_row else next(
            (list(config) for config, row in configs.items() if row.get("seed")), None)
        if seed_config and tuple(seed_config) in configs and configs[tuple(seed_config)]["us"]:
            seed_us, mark = configs[tuple(seed_config)]["us"]["rank0"], ""
        elif seed_row:
            seed_us, mark = seed_row["us"]["fi"]["rank0"], "*"
        else:
            seed_us, mark = None, ""
        cells = [f"{hidden}x{n_rows}", f"{hidden * n_rows * ELEMENT_BYTES / 1024:.0f}",
                 name(seed_config) if seed_config else "-", f"{seed_us:.1f}{mark}" if seed_us else "-"]
        best_rd = None
        for variant in variants:
            group = [row for row in timed if row["config"][0] == variant]
            if group:
                best = min(group, key=lambda row: row["us"]["rank0"])
                best_us = best["us"]["rank0"]
                cells += [f"{best['config'][1]}x{best['config'][2]} {best_us:.1f}", near_blocks(group, best_us)]
                if variant == "RECURSIVE_DOUBLING":
                    best_rd = best_us
            else:
                cells += ["-", "-"]
        best = min(timed, key=lambda row: row["us"]["rank0"]) if timed else None
        cells.append(f"{name(best['config'])} {best['us']['rank0']:.1f}" if best else "-")
        cells.append(f"{seed_us / best_rd:.2f}" if seed_us and best_rd else "-")
        cells.append(f"{seed_us / best['us']['rank0']:.2f}" if seed_us and best else "-")
        cells.append(f"{seed_row['us']['nccl_into']['rank0']:.1f}" if seed_row else "-")
        tuned_row = tuned.get((hidden, n_rows))
        cells += [name(tuned_row["config"]), f"{tuned_row['us']['fi']['rank0']:.1f}"] if tuned_row else ["-", "-"]
        bad = sum(not row["fi_matches_nccl"] for row in configs.values())
        bad += sum(not row["fi_matches_nccl"] for row in (seed_row, tuned_row) if row)
        cells.append(str(bad))
        print("| " + " | ".join(cells) + " |")
    print()

    for row in by_phase["tune"]:
        # vllm-65359's single tune row names no group.
        group = f" {row['hiddens']} x {row['batches']}" if "hiddens" in row else ""
        winners = ", ".join(f"{shape} {name(config)}" for shape, config in row["winners"].items())
        print(f"tune{group}: {row['seconds']} s, winners {winners}\n")

    # H2: if time grows with blocks more steeply at large payloads, the extra cost is contention among blocks pushing
    # remote stores; a per-block cost flat in payload would point at the per-block peer barriers instead.
    rd = {shape: [row for row in configs.values() if row["us"] and row["config"][0] == "RECURSIVE_DOUBLING"]
          for shape, configs in sweep.items()}
    rd = {shape: group for shape, group in rd.items() if group}
    if rd:
        blocks = sorted({row["config"][1] for group in rd.values() for row in group})
        print("RD time over the best RD geometry, best thread count per block count (H2)\n")
        print("| shape | KB/rank | " + " | ".join(map(str, blocks)) + " |")
        print("|---|---|" + "---|" * len(blocks))
        for hidden, n_rows in sorted(rd, key=lambda shape: (shape[0] * shape[1], shape[0])):
            group = rd[hidden, n_rows]
            best_us = min(row["us"]["rank0"] for row in group)
            per_block = {}
            for row in group:
                b = row["config"][1]
                per_block[b] = min(per_block.get(b, float("inf")), row["us"]["rank0"])
            print(f"| {hidden}x{n_rows} | {hidden * n_rows * ELEMENT_BYTES / 1024:.0f} | "
                  + " | ".join(f"{per_block[b] / best_us:.2f}" if b in per_block else "-" for b in blocks) + " |")
        print()
