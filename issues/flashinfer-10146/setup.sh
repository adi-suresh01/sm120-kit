#!/usr/bin/env bash
# All of flashinfer#10146's measurement on one 8-GPU box: pick the seven arms' GPU sets from NVML, move FlashInfer to
# 0.7.6, record the box, load the all-gather module once, then run ag_bench.py on each arm in order of value. Exits
# non-zero only when the box cannot answer the question (not 8 GPUs, or no 4+4 split for the TP8 arms), which makes
# `harness watch` destroy it and look again. A missing TP4 or TP2 set skips only that arm: the TP8 pair carries the
# PR's numbers and is what the machine filter targets, and a box with that split but no PIX pair (say) still
# measures every other link type, so destroying it would throw away five arms for one. Everything else is a result
# recorded in runs.tsv.
set -euo pipefail

here=$(cd "$(dirname "$0")" && pwd)
kit=$(cd "$here/../.." && pwd)
out="$kit/results/flashinfer-10146"
runs="$out/runs.tsv"
mkdir -p "$out"
printf 'name\trc\tseconds\tlog\n' >"$runs"
# CUDA_VISIBLE_DEVICES below names GPUs by nvidia-smi index, which gpu_sets.py reads through NVML in the same order.
export CUDA_DEVICE_ORDER=PCI_BUS_ID

gpus=$(timeout 60 nvidia-smi -L | grep -c '^GPU ' || true)
if [[ $gpus != 8 ]]; then
    echo "this study needs 8 GPUs; nvidia-smi lists ${gpus:-none}" >&2
    exit 1
fi

# The box's watchdog destroys it at HARNESS_DEADLINE_EPOCH, and `down` still has to pull the results, so no run starts
# unless its time limit ends this long before the deadline.
reserve_s=600
deadline=${HARNESS_DEADLINE_EPOCH:-0}
last_rc=0

# Usage: run <name> <limit_s> <log> <command>...   Always returns 0; the outcome is in runs.tsv and $last_rc.
run() {
    local name=$1 limit=$2 log=$3 start
    shift 3
    if (( deadline > 0 && $(date +%s) + limit + reserve_s > deadline )); then
        printf '%s\tskipped\t0\t%s\n' "$name" "${log#"$out"/}" >>"$runs"
        echo "skip $name: under $(( limit + reserve_s )) s left before the deadline"
        last_rc=skipped
        return 0
    fi
    echo "$(date -u +%H:%M:%S) $name (limit ${limit}s)"
    start=$(date +%s)
    last_rc=0
    timeout -k 20 "$limit" "$@" >"$log" 2>&1 || last_rc=$?
    printf '%s\t%s\t%s\t%s\n' "$name" "$last_rc" "$(( $(date +%s) - start ))" "${log#"$out"/}" >>"$runs"
    # A worker torchrun lost track of after a timeout can still spin in a kernel, and the next run needs every GPU.
    pkill -9 -f "$here/ag_bench.py" 2>/dev/null || true
    bash "$kit/harness/pod/wait_gpu_idle.sh" 120 >>"$log" 2>&1 ||
        echo "$name: a GPU is still busy after 120 s" | tee -a "$log"
}

# The layout decides whether this box is worth the rest, so it goes before the downloads and the module load.
sets_rc=0
python3 -I "$here/gpu_sets.py" >"$out/gpu_sets.txt" 2>&1 || sets_rc=$?
cat "$out/gpu_sets.txt"
if [[ $sets_rc != 0 ]]; then
    # gpu_sets.py exits 0 with or without the sets, so a crash is the image's and would end every box the same way.
    echo "gpu_sets.py exited $sets_rc; no arm can run, see gpu_sets.txt"
    echo "setup done"
    exit 0
fi
field_of() { awk -v arm="$1" -v n="$2" '$1 == arm && $2 != "none" {print $n}' "$out/gpu_sets.txt"; }
if [[ -z $(field_of tp8-ordered 2) || -z $(field_of tp8-interleaved 2) ]]; then
    echo "no 4+4 split on this box; see gpu_sets.txt" >&2
    exit 2
fi

# About 350 MB of wheels; the limit only has to catch a stalled index.
run fi-install 600 "$out/fi_install.log" bash "$here/fi_install.sh"
if [[ $last_rc != 0 ]]; then
    # The all-gather sources are the same in 0.7.3 and 0.7.6 (fi_install.sh), so whichever FlashInfer the failed
    # install left still measures the code under test; env_extra.txt and every row record the version that ran.
    echo "FlashInfer 0.7.6 did not install ($last_rc); the arms run on what is installed, see fi_install.log"
fi

echo "$(date -u +%H:%M:%S) env_extra"
bash "$here/env_extra.sh" "$out" >"$out/env_extra.txt" 2>&1 || echo "env_extra.sh exited $?; see env_extra.txt"

# Eight ranks reaching an unbuilt JIT module at once would each wait on the build inside the bench's step limit.
run jit-build 900 "$out/jit_build.log" python3 -c \
    'from flashinfer.comm.pcie_ipc_collectives._ag_rs_module import get_pcie_ipc_ag_rs_module as get; get(); print("built")'
if [[ $last_rc != 0 ]]; then
    # The same image fails the same way on every box, so this is a result to pull, not a reason to rent another.
    echo "the all-gather module did not build ($last_rc); no arm can run, see jit_build.log"
    echo "setup done"
    exit 0
fi

# Usage: bench_arm <arm> <limit_s>
bench_arm() {
    local arm=$1 limit=$2 order
    order=$(field_of "$arm" 2)
    if [[ -z $order ]]; then
        printf '%s\tmissing\t0\tgpu_sets.txt\n' "$arm" >>"$runs"
        echo "skip $arm: $(awk -v arm="$arm" '$1 == arm {sub(/^[^ ]+ [^ ]+ /, ""); print}' "$out/gpu_sets.txt")"
        return 0
    fi
    run "$arm" "$limit" "$out/$arm.log" env CUDA_VISIBLE_DEVICES="$order" \
        torchrun --standalone --nproc_per_node="$(awk -F, '{print NF}' <<<"$order")" "$here/ag_bench.py" \
        --arm "$arm" --links "$(field_of "$arm" 3)" --out "$out"
}

# Limits are about twice each arm's estimate from the 2026-11-25 timings (README.md); a later arm starts only if its
# limit still ends reserve_s before the deadline, so a slow boot drops the last TP2 arm first.
bench_arm tp8-ordered 600
bench_arm tp8-interleaved 600
bench_arm tp4-socket 900
bench_arm tp4-split 900
bench_arm tp2-pix 420
bench_arm tp2-sys 420
bench_arm tp2-node 420

python3 -I "$here/summarize.py" "$out" >"$out/summary.txt" 2>&1 || echo "summarize.py exited $?; the raw rows are in $out"
cat "$out/summary.txt"
echo "setup done"
