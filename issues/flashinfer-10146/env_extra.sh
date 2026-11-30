#!/usr/bin/env bash
# Records what env_report.sh leaves out and an all-gather number depends on: PCIe links, power and clock limits, P2P
# write and atomics support, CPU sockets and NUMA layout, the host's IOMMU settings, the NCCL torch loads, and the
# FlashInfer packages after setup's upgrade (env_report.sh runs before it, so its flashinfer-python line is the
# image's). The harness keeps the P2P read matrix. Usage: env_extra.sh <results_dir>   (writes nvidia-smi-q.txt
# there, the rest to stdout)
set -euo pipefail

out=${1:?usage: $0 <results_dir>}
section() { printf '\n## %s\n' "$1"; }
# A wedged GPU can hang nvidia-smi; a missing tool or field is noted and the record goes on.
try() { timeout 60 "$@" || echo "($1 failed: exit $?)"; }

section "GPUs: PCI address, PCIe link, power, clocks"
fields=(index name pci.bus_id vbios_version pcie.link.gen.max pcie.link.gen.current pcie.link.width.max
    pcie.link.width.current power.limit power.default_limit power.max_limit clocks.max.sm clocks.max.memory
    persistence_mode compute_mode)
try nvidia-smi --query-gpu="$(IFS=,; echo "${fields[*]}")" --format=csv
try nvidia-smi -q >"$out/nvidia-smi-q.txt"
echo "full nvidia-smi -q in nvidia-smi-q.txt"

# The all-gather kernels push with volatile peer stores and spin on peer flags, so P2P write support is the one that
# matters; atomics are listed because vllm#47979 found them off on every PRO 6000 pair.
for cap in w a n; do
    section "P2P matrix: topo -p2p $cap"
    try nvidia-smi topo -p2p "$cap"
done

section "CPU"
try lscpu
section "NUMA"
if command -v numactl >/dev/null; then
    try numactl -H
else
    grep -H . /sys/devices/system/node/node*/cpulist || true
fi

section "Host kernel and IOMMU"
cat /proc/driver/nvidia/version 2>/dev/null || true
cat /proc/cmdline
echo "iommu groups: $(find /sys/kernel/iommu_groups -mindepth 1 -maxdepth 1 2>/dev/null | wc -l)"

section "NCCL and FlashInfer packages"
python3 -I - <<'EOF'
from importlib.metadata import PackageNotFoundError, version

import torch

for pkg in ("flashinfer-python", "flashinfer-jit-cache", "flashinfer-jit-cache-sm120f", "flashinfer-cubin", "torch",
            "nvidia-nccl-cu13"):
    try:
        print(f"{pkg}=={version(pkg)}")
    except PackageNotFoundError:
        print(f"{pkg}: not installed")
print("torch cuda", torch.version.cuda, "nccl", ".".join(map(str, torch.cuda.nccl.version())))
with open("/proc/self/maps") as maps:
    print("libnccl mapped by torch:", sorted({line.split()[-1] for line in maps if "libnccl.so" in line}))
print("gpus visible to torch:", torch.cuda.device_count())
EOF

# Which kernel wheels FlashInfer accepted, in its own words: a provider it ignores means the module is JIT-compiled.
section "flashinfer show-config"
timeout 180 flashinfer show-config || echo "(flashinfer show-config failed: exit $?)"
