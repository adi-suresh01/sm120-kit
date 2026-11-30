#!/usr/bin/env bash
# Moves the image's FlashInfer 0.7.3 to 0.7.6, the release the PR's numbers are quoted against. The all-gather's
# Python (policy, tuner, workspace, topology) and CUDA sources are byte-identical in 0.7.3, 0.7.6 and main c15d50bc,
# so the upgrade changes the build, not the code under test.
set -euo pipefail

want=0.7.6
pins=$(mktemp)
# flashinfer-python lists torch with no version. Pinning torch and NCCL to the image's keeps a resolver from moving
# them, so the TP8 rows differ from 2026-11-25's (same image, same box) only in FlashInfer.
python3 -I - >"$pins" <<'EOF'
from importlib.metadata import version

for pkg in ("torch", "nvidia-nccl-cu13"):
    print(f"{pkg}=={version(pkg)}")
EOF
cat "$pins"

pip_install() {
    python3 -m pip install --quiet --break-system-packages "$@" || python3 -m pip install --quiet "$@"
}
pip_install --constraint "$pins" "flashinfer-python==$want"
# 0.7.6 ignores kernel wheels of another version (flashinfer/jit/env.py), which would turn the module load into a
# JIT compile with the image's nvcc instead of the release's AOT build. The jit-cache is a shim plus one provider per
# architecture; only the sm_120 one is needed. flashinfer-cubin stays at 0.7.3: the all-gather loads no cubins, a
# mismatched cubin wheel only logs a warning, and 0.7.6's is a 1.8 GB download.
pip_install --no-deps --index-url https://flashinfer.ai/whl/cu130 \
    "flashinfer-jit-cache==$want+cu130" "flashinfer-jit-cache-sm120f==$want+cu130"

python3 -I - "$want" "$pins" <<'EOF'
import sys
from importlib.metadata import version

want, pins = sys.argv[1], sys.argv[2]
for line in open(pins).read().split():
    pkg, pinned = line.split("==")
    assert version(pkg) == pinned, f"{pkg} moved from {pinned} to {version(pkg)}"
assert version("flashinfer-python") == want, f"flashinfer-python is {version('flashinfer-python')}"
for pkg in ("flashinfer-jit-cache", "flashinfer-jit-cache-sm120f"):
    assert version(pkg).startswith(f"{want}+"), f"{pkg} is {version(pkg)}; FlashInfer would ignore it"
print("flashinfer-python", version("flashinfer-python"), "jit-cache", version("flashinfer-jit-cache"),
      "sm120f", version("flashinfer-jit-cache-sm120f"), "cubin", version("flashinfer-cubin"))
EOF
