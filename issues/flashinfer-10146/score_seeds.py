"""Scores candidate recursive-doubling seed rules on ag_bench.py's sweep rows: at every (arm, shape) point, the time
at the geometry a rule picks over the best swept geometry of the same variant, then the worst and median ratio per
world size and overall. Stdlib only, so it runs on pulled rows anywhere.

A rule's geometry that the sweep did not time at a point is reported as not swept, never interpolated. The
issues/vllm-65359 sweep left the seed out when its block count was off the tuner's grid (9, 18, 36, 45 blocks); there
the seed phase's own timing of the same geometry stands in and is marked *. At TP4 the policy seeds FLAT_PUSH below
256 KB; --variant FLAT_PUSH scores the rules against that variant's sweep instead (H3).
Usage: score_seeds.py <rows.jsonl | results dir>... [--variant RECURSIVE_DOUBLING] [--metric rank0] [--bound 1.15]
"""

import argparse
import json
import statistics
from collections import defaultdict, namedtuple
from pathlib import Path

PACK_BYTES = 16
ELEMENT_BYTES = 2  # ag_bench.py runs bf16 only
Point = namedtuple("Point", "arm ws hidden rows payload max_blocks times seed")


def threads_for(num_packs):
    """all_gather_policy._threads_for, unchanged from FlashInfer 0.7.3 to main c15d50bc."""
    if num_packs <= 1024:
        return 64
    if num_packs <= 4096:
        return 128
    if num_packs <= 16384:
        return 256
    return 512


def current(payload, max_blocks):
    """get_pcie_ipc_all_gather_launch_config's grid: one 16-byte pack per thread, capped at the workspace's blocks."""
    packs = payload // PACK_BYTES
    threads = threads_for(packs)
    return min(max_blocks, -(-packs // threads)), threads


def fixed(blocks, threads):
    return lambda payload, max_blocks: (blocks, threads)


def one_then_two(payload, max_blocks):
    """On 2026-11-25 one block of 512 was the best RD geometry at 1.4 MB and two at 2.9 MB, on both TP8 placements;
    2 MB splits them and is a point of this kit's sweep."""
    return (1 if payload < 2 * 1024 * 1024 else 2), 512


RULES = {
    "current": current,
    "1x512": fixed(1, 512),
    "2x512": fixed(2, 512),
    "2x256": fixed(2, 256),
    "1x256": fixed(1, 256),
    "1x512<2MB<=2x512": one_then_two,
}


def load(paths):
    """Rows by arm in the order given; within an arm a later row replaces an earlier one for the same point."""
    arms = defaultdict(list)
    for path in map(Path, paths):
        for file in sorted(path.glob("*.jsonl")) if path.is_dir() else [path]:
            for line in file.read_text().splitlines():
                if line.strip():
                    row = json.loads(line)
                    # The harness writes its own .jsonl files (events, verdicts) beside the bench's.
                    if "arm" in row and "phase" in row:
                        arms[row["arm"]].append(row)
    return arms


def points(arms, variant, metric):
    found = []
    for order, (arm, rows) in enumerate(arms.items()):
        topology = next((row for row in rows if row["phase"] == "topology"), None)
        if topology is None:
            print(f"{arm}: no topology row, skipped")
            continue
        # vllm-65359's rows carry no world_size; their CUDA_VISIBLE_DEVICES lists one GPU per rank.
        ws = topology.get("world_size") or len(topology["cuda_visible_devices"].split(","))
        swept = defaultdict(dict)
        seeded = {}
        for row in rows:
            if row["phase"] == "sweep" and row["us"] and row["config"][0] == variant:
                swept[row["hidden"], row["rows"]][tuple(row["config"][1:])] = row["us"][metric]
            elif row["phase"] == "seed" and row["fi_matches_nccl"]:
                seeded[row["hidden"], row["rows"]] = (row["config"], row["us"]["fi"][metric])
        for (hidden, n_rows), times in swept.items():
            payload = hidden * n_rows * ELEMENT_BYTES
            found.append((-ws, order, payload, hidden, Point(arm, ws, hidden, n_rows, payload, topology["max_blocks"],
                                                            times, seeded.get((hidden, n_rows)))))
    return [entry[-1] for entry in sorted(found)]


def score(point, rule, variant):
    """(ratio or None, blocks, threads, mark) for one rule at one point."""
    blocks, threads = rule(point.payload, point.max_blocks)
    best = min(point.times.values())
    if (blocks, threads) in point.times:
        return point.times[blocks, threads] / best, blocks, threads, ""
    if point.seed and point.seed[0] == [variant, blocks, threads]:
        return point.seed[1] / best, blocks, threads, "*"
    return None, blocks, threads, ""


def where(ranked, index):
    """The index-th worst ratio and its point, or - when there are fewer."""
    if index >= len(ranked):
        return "-"
    ratio, point = ranked[index]
    return f"{ratio:.2f} ({point.arm} {point.hidden}x{point.rows})"


def cell(name, result):
    ratio, blocks, threads, mark = result
    geometry = "" if name == f"{blocks}x{threads}" else f" {blocks}x{threads}"
    return f"-{geometry}" if ratio is None else f"{ratio:.2f}{geometry}{mark}"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("rows", nargs="+", help="ag_bench.py .jsonl files or results directories")
    parser.add_argument("--variant", default="RECURSIVE_DOUBLING", choices=("RECURSIVE_DOUBLING", "FLAT_PUSH"))
    parser.add_argument("--metric", default="rank0", choices=("rank0", "slowest"))
    parser.add_argument("--bound", type=float, default=1.15, help="H1's bound on a good seed's ratio")
    args = parser.parse_args()

    scored = points(load(args.rows), args.variant, args.metric)
    if not scored:
        print(f"no timed {args.variant} sweep rows")
        return
    results = [{name: score(point, rule, args.variant) for name, rule in RULES.items()} for point in scored]

    print(f"## Each rule's {args.metric} time over the best swept {args.variant} geometry\n")
    print("* timed in the seed phase, not the sweep; - the rule's geometry was not swept at that point\n")
    print("| arm | ws | shape | KB/rank | best | " + " | ".join(RULES) + " |")
    print("|---|---|---|---|---|" + "---|" * len(RULES))
    for point, result in zip(scored, results):
        best = min(point.times, key=point.times.get)
        print(f"| {point.arm} | {point.ws} | {point.hidden}x{point.rows} | {point.payload / 1024:.0f} | "
              f"{best[0]}x{best[1]} {point.times[best]:.1f} | "
              + " | ".join(cell(name, result[name]) for name in RULES) + " |")

    print(f"\n## Summary: ratio to the best swept {args.variant} geometry, bound {args.bound}x\n")
    print(f"| rule | ws | points | not swept | worst | next worst | median | <= {args.bound}x |")
    print("|---|---|---|---|---|---|---|---|")
    world_sizes = sorted({point.ws for point in scored}, reverse=True)
    for name in RULES:
        for ws in world_sizes + (["all"] if len(world_sizes) > 1 else []):
            group = [(point, result[name][0]) for point, result in zip(scored, results) if ws in ("all", point.ws)]
            ranked = sorted(
                ((ratio, point) for point, ratio in group if ratio is not None),
                key=lambda pair: pair[0],
                reverse=True,
            )
            ratios = [ratio for ratio, _ in ranked]
            median = f"{statistics.median(ratios):.2f}" if ratios else "-"
            within = sum(ratio <= args.bound for ratio in ratios)
            print(f"| {name} | {ws} | {len(group)} | {len(group) - len(ratios)} | {where(ranked, 0)} | "
                  f"{where(ranked, 1)} | {median} | {within} |")


if __name__ == "__main__":
    main()
