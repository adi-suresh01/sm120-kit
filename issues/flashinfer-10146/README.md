# flashinfer#10146: PCIe IPC all-gather seed grid for recursive doubling

https://github.com/flashinfer-ai/flashinfer/issues/10146 (data source: issues/vllm-65359, vllm-project/vllm#65359)

## Question

`get_pcie_ipc_all_gather_launch_config` sizes the recursive-doubling (RD) grid at one 16-byte pack per thread,
`blocks = min(max_blocks, ceil(num_packs / threads))` (`flashinfer/comm/pcie_ipc_collectives/all_gather_policy.py`
L149, unchanged v0.7.3 to main c15d50bc). On 8x RTX PRO 6000 at TP8 (issues/vllm-65359, 2026-11-25) the fastest RD
geometry was 1 to 3 blocks at every shape on both placements, and the seed's 9 to 64 blocks ran 2.0x to 4.3x slower
from 72 KB per rank up. A fixed 1x512 was within 1.12x of the best at 11 of 12 points (1.33x worst).

The PR replaces the RD seed grid with one that does not grow with payload. Before it can go in, the data has to
cover what the policy covers: TP2 and TP4 as well as TP8, payloads from a few KB to several MB, and more than one
link type per world size.

Precedent in the same module: the reduce-scatter seed already caps its TP8 `TOPOLOGY_CYCLIC` grid at 4 blocks
(>= 1 MB) or 8 (`reduce_scatter_policy.py`, `grid_cap`). The all-gather seed has no cap besides `max_blocks`.

## Kernel notes (include/flashinfer/comm/pcie_ipc_all_gather.cuh)

- `recursive_doubling_kernel`: every block grid-strides over the shard's 16 B packs. Step 1 pushes the rank's shard
  to `rank ^ (W/2)` with volatile stores into the peer's staging slot; each later step relays everything known so
  far to `rank ^ mask`, so the bytes pushed double per step (TP8: 1, 2, 4 shards).
- `block_peer_barrier` runs per block per step: thread 0 does `fence_system`, a release store into the peer's flag
  and a spin on its own flag. So block count sets how many independent cross-GPU flag handshakes run per step.
- Which step crosses sockets depends on rank order. On the 11-25 box, ordered `0..7` crosses at step 1 (1 shard),
  interleaved `0,4,1,5,2,6,3,7` crosses at step 3 (4 shards); interleaved was still faster at the best geometry
  (1171 vs 1643 us at 1.4 MB). Not explained yet.
- At 9 KB the seed's 9 blocks cost little on ordered (1.08x), so a fixed per-block barrier cost alone does not
  explain the large-payload gap. Contention among many blocks pushing remote stores is the other candidate.

## Hypotheses

- H1: a fixed small RD grid is within ~1.15x of the best RD geometry at every world size, placement and payload
  tested, while the current seed is up to ~4x off. Confirmed if one (blocks, threads) pair, or a two-step rule by
  payload, stays within that bound everywhere. Killed if the best grid moves with world size or link type enough
  that one rule cannot hold; then the seed needs a topology input.
- H2: the large-payload gap is contention, not barrier count. Read from time vs blocks at fixed payload: a cost
  growing with payload x blocks points to contention; a cost per block that is flat in payload points to barriers.
  Explains the change in the PR text; does not gate it.
- H3: TP4 `FLAT_PUSH` (seed below 256 KB) has the same over-sized grid. Read from the TP4 sweeps; if it does, the
  PR covers it too.

## Matrix (one 8x RTX PRO 6000 box, 2 sockets, GPUs in PCIe switch pairs)

| arm | GPUs (gpu_sets.py, from NVML) | links | ws | on 153419 |
|---|---|---|---|---|
| tp8-ordered | island A then island B of the 4+4 split | PIX / NODE / SYS, 4+4 | 8 | 0-7 |
| tp8-interleaved | a0,b0,a1,b1,... | same GPUs, ranks alternate sockets | 8 | 0,4,1,5,2,6,3,7 |
| tp4-socket | island A | PIX + NODE | 4 | 0,1,2,3 |
| tp4-split | a PIX pair per island, A's first (RD step 1 crosses) | PIX + SYS | 4 | 0,1,4,5 |
| tp2-pix | first pair at PIX | PIX | 2 | 0,1 |
| tp2-node | first pair at NODE | NODE | 2 | 0,2 |
| tp2-sys | first pair at SYS | SYS | 2 | 0,4 |

Each arm: seed, full sweep of the tuner's candidate set (the seed plus every launchable config of every variant,
bit-exact vs `all_gather_into_tensor` with a NaN-filled output, on a fresh input per check and a different seed per
rank, so stale staging bytes or a shard in the wrong slot cannot pass), tune, tuned. Payloads per rank, bf16:
hidden 4096 x rows 1, 4, 16, 64, 128, 256, 512 (8 KB to 4 MB) plus Lei's six shapes (hidden 256 and 5120 x rows 18,
144, 288).
FlashInfer 0.7.6 (the PR targets main). The all-gather's Python and CUDA sources are byte-identical in 0.7.3, 0.7.6
and main c15d50bc, so the 2026-11-25 rows (0.7.3) and these differ only in the build.

Offline: from the sweep rows, score candidate seeds (fixed grids and payload rules) by worst and median ratio to
the best RD geometry per point. The PR's numbers come from these rows; no second rental unless review asks for one.

## Kit

- `gpu_sets.py`: reads NVML pair levels and prints each arm's GPU order and links, or `none` with the reason.
- `fi_install.sh`: flashinfer-python 0.7.6 with torch and NCCL pinned to the image's, plus the matching jit-cache shim
  and its sm120f provider (FlashInfer ignores kernel wheels of another version). flashinfer-cubin stays at 0.7.3: the
  all-gather loads no cubins.
- `ag_bench.py`: seed, sweep, tune, tuned per arm; one JSON row per measurement in `<arm>.jsonl`. Two workspaces, one
  per row-count group, so the tuner tunes exactly the 13 measured shapes.
- `setup.sh`: GPU sets first (exits non-zero on a box without 8 GPUs or a 4+4 split; a missing TP4/TP2 set skips that
  arm only), FlashInfer upgrade, env record, one module load, then the arms in matrix order.
- `summarize.py`: per arm, seed vs best RD vs best overall per shape, block counts within 10% of each variant's best,
  NCCL and the tuner's pick, and RD time against block count (H2), in `summary.txt`.
- `score_seeds.py`: offline, stdlib only. Ratio of each candidate seed rule's geometry to the best swept geometry at
  every (arm, shape), worst and median per world size and overall. On the 2026-11-25 rows it gives 1x512 within
  1.12x at 11 of 12 points, 1.33x worst (ordered 5120x18).

## Hardware and time

Vast 8x RTX PRO 6000 Server Edition, 2-socket box with a 4+4 split (same filter as vllm-65359). About 12 min for the
image and gates (2026-11-25), 2-5 min for the FlashInfer wheels, the env record and the module load, then the arms.
Estimates come from a per-config time model built on the 2026-11-25 sweep rows (it reproduces that run's sweep and
tune phases within 3%), with a TP4 call taken as 0.5-0.8x and a TP2 call as 0.3-0.6x a TP8 call, since neither was
measured:

| arm | configs swept | estimate | limit |
|---|---|---|---|
| tp8-ordered | 523 | 5.1 min | 600 s |
| tp8-interleaved | 510 | 5.1 min | 600 s |
| tp4-socket, tp4-split | 1016 each | 7.0-8.7 min each | 900 s each |
| tp2-pix, tp2-sys, tp2-node | 510 each | 2.9-4.0 min each | 420 s each |

About 33 min of arms, 40 at the slow end, so they end 47-57 min into the 72 min window. An arm starts only if its
limit still ends 10 min (the pull reserve) before the deadline. At the slow end with a 5 min JIT compile, tp2-node
may not start; a slower boot drops the TP2 arms from the end of the list first.
`planned_hours = 1.2`. Quote in docs/private/targets.md.

## Results

### 2026-11-30, 8x RTX PRO 6000 Server Edition, Vast machine 153419 (Romania, same box as vllm-65359 on 11-25)

Dual Xeon Platinum 8568Y+, GPUs 0-3 and 4-7 per socket, PCIe switch pairs at PIX (0-1, 2-3, 4-5, 6-7), NODE inside
each socket, SYS across; driver 595.91.07. `gpu_sets.py` picked the README matrix exactly (tp4-split 0,1,4,5;
tp2-node 0,2; tp2-sys 0,4). Ready 1 min after create; all seven arms finished rc 0 (272, 272, 355, 419, 27, 26, 24 s).

The FlashInfer 0.7.6 install failed (pip `ResolutionImpossible` on the torch 2.14.0 / NCCL pins, fi_install.log), so
every row ran on the image's 0.7.3. The all-gather Python, the `.cu`/`.cuh` sources and the module build spec are
byte-identical in 0.7.3, 0.7.6 and main c15d50bc, so the rows describe the code the PR changes. Every seed, sweep and
tuned row (4,777 across seven arms) matched NCCL `all_gather_into_tensor` bit for bit, with fresh input per check.

Ratio of a rule's config time to the best config of any variant at each (arm, shape) point, rank 0:

| rule | TP8 worst / median / <=1.15x | TP4 worst / median / <=1.15x | TP2 worst / median / <=1.15x |
|---|---|---|---|
| shipped seed | 4.25 / 2.38 / 9 of 26 | 13.22 / 2.18 / 2 of 26 | 1.06 / 1.01 / 39 of 39 |
| RD grid capped at 2 (seed threads), TP4 RD always | 1.61 / 1.00 / 21 of 26 | 1.13 / 1.00 / 26 of 26 | unchanged |
| TP8 RD 1x512, TP4 RD always at min(2, useful) x 512 | 1.26 / 1.00 / 25 of 26 | 1.08 / 1.00 / 26 of 26 | unchanged |
| RD grid capped at 3 (seed threads), TP4 RD always | 3.88 / 1.90 / 9 of 26 | 3.76 / 2.18 / 10 of 26 | unchanged |

- H1, refined. One small grid does not fit every world size, but one per world size does. TP2 is the opposite case:
  from 512 KB up its best grids are 24 to 48 blocks and the shipped seed is within 1.06x everywhere, so the PR leaves
  TP2 alone. TP8 and TP4 want 1 or 2 blocks of 512 threads at every payload from 32 KB to 4 MB.
- H3 holds, and it is the larger problem at TP4. The seed's `FLAT_PUSH` below 256 KB per rank is 2.4x to 13.2x slower
  than recursive doubling at 32 KB to 180 KB. At its own best geometry `FLAT_PUSH` is still 2.0x to 8.6x slower than the
  best RD there, so this is the variant, not its grid. It ties RD only at 8 KB (21.2 vs 21.4 us).
- The one TP8 point the 1x512 rule misses is ordered 5120 x 18 (180 KB), where the copy engine (110 us) beats any RD;
  the seed switches to it only at 512 KB. Not in this PR's scope; noted for the issue.
- H2 unresolved. Grid size is not monotonic: a cap of 3 blocks is far worse than 2 or 4, matching the 11-25 rows where
  3, 12 and 32 blocks were 3-3.9x the best at 1.4 MB and 4-8, 16 and 24 were 1.2-1.35x.
- Tuner picks agree: TP4 picked RD at every shape (1 or 2 x 512 from 144 KB up); TP8 interleaved picked 1-2
  blocks from 32 KB up; TP2 picked 24-48 blocks from 512 KB up.
