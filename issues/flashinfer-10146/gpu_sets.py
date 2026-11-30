"""GPU sets for flashinfer#10146's seven arms, read from NVML so that nothing assumes one box's layout.

Prints one line per arm, `<arm> <CUDA_VISIBLE_DEVICES> <links>` with GPUs named by NVML (PCI bus) index, or
`<arm> none <reason>` when the box has no such set, then the pair levels as `#` lines for the record:
  tp8-ordered      island A then island B of the split FlashInfer calls ordered 4+4: every pair inside an island below
                   NVML_TOPOLOGY_SYSTEM, every pair across at or above it (decide_pcie_ipc_ag_rs_topology)
  tp8-interleaved  a0,b0,a1,b1,...: the same GPUs with each logical half spanning both islands
  tp4-socket       island A
  tp4-split        a PIX pair from each island, island A's first, so recursive doubling's first exchange crosses
                   sockets with one shard, as in tp8-ordered
  tp2-pix, tp2-node, tp2-sys   the first pair at exactly that level
Exits 0 with or without the sets; setup.sh decides what a missing one means.
"""

import itertools

try:
    import pynvml
except ImportError:
    from vllm.third_party import pynvml

ARMS = ("tp8-ordered", "tp8-interleaved", "tp4-socket", "tp4-split", "tp2-pix", "tp2-node", "tp2-sys")
SYSTEM = pynvml.NVML_TOPOLOGY_SYSTEM
NAMES = {
    pynvml.NVML_TOPOLOGY_INTERNAL: "INT",
    pynvml.NVML_TOPOLOGY_SINGLE: "PIX",
    pynvml.NVML_TOPOLOGY_MULTIPLE: "PXB",
    pynvml.NVML_TOPOLOGY_HOSTBRIDGE: "PHB",
    pynvml.NVML_TOPOLOGY_NODE: "NODE",
    SYSTEM: "SYS",
}

pynvml.nvmlInit()
count = pynvml.nvmlDeviceGetCount()
handles = [pynvml.nvmlDeviceGetHandleByIndex(i) for i in range(count)]
level = {
    (i, j): pynvml.nvmlDeviceGetTopologyCommonAncestor(handles[i], handles[j])
    for i in range(count)
    for j in range(count)
    if i != j
}


def links(gpus):
    values = sorted({level[pair] for pair in itertools.combinations(gpus, 2)})
    return "+".join(NAMES.get(value, str(value)) for value in values)


def first_pair(gpus, value):
    return next((pair for pair in itertools.combinations(gpus, 2) if level[pair] == value), None)


def four_plus_four():
    if count != 8:
        return None
    for island_a in itertools.combinations(range(count), 4):
        # Fixing GPU 0 in island A visits each split once.
        if 0 not in island_a:
            continue
        island_b = tuple(i for i in range(count) if i not in island_a)
        inside_local = all(
            level[pair] < SYSTEM for island in (island_a, island_b) for pair in itertools.combinations(island, 2)
        )
        across_system = all(level[i, j] >= SYSTEM for i in island_a for j in island_b)
        if inside_local and across_system:
            return island_a, island_b
    return None


found = {}
missing = {}
islands = four_plus_four()
if islands is None:
    for arm in ARMS[:4]:
        missing[arm] = f"no 4+4 split among {count} GPUs with every pair inside below SYS and every pair across at SYS"
else:
    island_a, island_b = islands
    found["tp8-ordered"] = island_a + island_b
    found["tp8-interleaved"] = tuple(gpu for pair in zip(island_a, island_b) for gpu in pair)
    found["tp4-socket"] = island_a
    pix_a = first_pair(island_a, pynvml.NVML_TOPOLOGY_SINGLE)
    pix_b = first_pair(island_b, pynvml.NVML_TOPOLOGY_SINGLE)
    if pix_a and pix_b:
        found["tp4-split"] = pix_a + pix_b
    else:
        missing["tp4-split"] = "no PIX pair in each island"
for arm, value in (
    ("tp2-pix", pynvml.NVML_TOPOLOGY_SINGLE),
    ("tp2-node", pynvml.NVML_TOPOLOGY_NODE),
    ("tp2-sys", SYSTEM),
):
    pair = first_pair(range(count), value)
    if pair:
        found[arm] = pair
    else:
        missing[arm] = f"no GPU pair at {NAMES[value]}"

for arm in ARMS:
    if arm in found:
        print(arm, ",".join(map(str, found[arm])), links(found[arm]))
    else:
        print(arm, "none", missing[arm])
print("# NVML pair levels by nvidia-smi index")
print("#      " + " ".join(f"GPU{j:<2}" for j in range(count)))
for i in range(count):
    cells = ("X" if i == j else NAMES.get(level[i, j], str(level[i, j])) for j in range(count))
    print(f"# GPU{i:<2} " + " ".join(f"{value:<5}" for value in cells))
