# sm120-kit

Reproduce, root-cause, and fix LLM serving bugs on NVIDIA sm_120 GPUs (RTX PRO 6000 Blackwell, RTX 5090) and on
PCIe-only multi-GPU servers, where vLLM, SGLang and FlashInfer get less testing than on datacenter parts.

Each folder under `issues/` is one upstream issue or deployment question: the reporter's setup, hypotheses, an
experiment matrix, and a `harness.toml` that runs the matrix on a rented GPU. Results go in the folder's README.

## Results

| Kit | Question | Outcome |
|---|---|---|
| [vllm-49476](issues/vllm-49476) | b12x MoE workspace OOM, then CUDA-graph Xid 31 | Reproduced. The graph crash is a `-1` padding id in `topk_ids` indexed by FlashInfer 0.7.0.post1's b12x kernels; fixed by FlashInfer 0.7.1. The OOM is fixed by vllm#60069 |
| [vllm-47990](issues/vllm-47990) | SM120 CUTLASS blockwise FP8 GEMM rejects N % 128 != 0 | Reproduced on v0.31.0. vllm#48588 rebased and verified; vllm#47988's guard falls back to Marlin, measured against padded CUTLASS |
| [vllm-56771](issues/vllm-56771) | DeepSeek-V4.1-Flash + DSpark illegal memory access in sparse-MLA prefill | Does not reproduce on FlashInfer 0.7.2 + vllm#60762 (10.7K and 106K prompts, graphs on). Loading at TP4 exposed a host-memory problem: data for vllm#58857 (merged) and our vllm#62110 |
| [vllm-61100](issues/vllm-61100) | Apertus-70B FP8 degenerates on sm_120 in 0.25.1 | Does not reproduce on this host; reporter-side splits posted |
| [sglang-44291](issues/sglang-44291) | Crashes serving Qwen3.8-Flash-Next NVFP4 on 2x PCIe PRO 6000 | Three bugs. Custom all-reduce with expandable segments: sglang#44448. EP2 + NEXTN expert ids: sglang#44480 (merged). TP2 block alignment: sglang#42566 validated |
| [sglang-33422](issues/sglang-33422) | DeepSeek-V4-Flash prefill 2-7K tok/s vs vLLM ~12.5K on 4x PRO 6000 | No gap on v0.5.22: 8,983 tok/s with the reporter's flags vs 8,171 for the vLLM recipe on 9 x 90K prompts; DP attention + EP4 reaches 11,756 |
| [puget-team-llm](issues/puget-team-llm) | Puget Systems Team LLM pack flags on 2x PRO 6000 Workstation, menu entry 4 (Qwen3.5-122B-A10B-AWQ) | As installed on a PCIe Gen 4 host, `--enforce-eager` with prefix caching off costs 2.75x output tok/s at 1 user and 4-6% at 16-64 users; the multi-user cost depends on the host (larger on the 10-19 host). The pack's `NCCL_P2P_DISABLE=1` never reaches the NVIDIA container; P2P on vs off is worth 0-5% |
| [vllm-54331](issues/vllm-54331) | Hybrid-GDN NVFP4 dies under saturation with CUDA graphs on (0.26-0.28) | Not reproduced. 25-min soaks at concurrency 70 on 0.28.0 and the nightly (text, bf16 KV), then on the report's own checkpoint with fp8 KV and xqa decode: 25 min of video and 15 of text, 0 failed requests |
| [sglang-44291-stack](issues/sglang-44291-stack) | The #44291 EP2 + NEXTN repro after sglang#44480 and the stack over it merged | Serves on the stock 10-21 nightly with no patches: GSM8K 0.995, accept length 2.94, 187.5 / 820 / 1,478 tok/s at concurrency 1 / 16 / 64 |
| [puget-team-llm-e7](issues/puget-team-llm-e7) | Puget Team LLM pack v1.1.0, menu entry 7 (Nemotron-3-Super-120B-A12B-NVFP4), exactly as installed | `--enforce-eager` with prefix caching off costs 7.2x output tok/s at 1 user, 3.3x at 16 and 1.7x at 64. Same answers (GSM8K 99 vs 98 of 100) |
| [sglang-49900](issues/sglang-49900) | DeepSeek-V4.1-Flash decodes one request slower than two on 4x PRO 6000 Server Edition (TP4 + EP4) | SGLang had no PRO 6000 config for the `[32, 32]` block-FP8 Triton GEMM, so every shape ran the default. Tuned configs cut dense FP8 GEMM time per decode step from 28.9 to 4.2 ms at one request (6.8x), one GPU, synthetic weights: sglang#50352 (merged) |
| [flashinfer-10146](issues/flashinfer-10146) | PCIe IPC all-gather seed grid on 8x PRO 6000 at TP8, TP4 and TP2 | The seed grid grows with payload: worst case 4.25x slower than the best config at TP8, 13.2x at TP4 (where it also picks `FLAT_PUSH`). One small grid per world size brings that to 1.26x and 1.08x, TP2 unchanged, every row bit-exact against NCCL: flashinfer#10150 |

## Upstream PRs

| PR | What | State |
|---|---|---|
| [sglang#44480](https://github.com/sgl-project/sglang/pull/44480) | Map expert ids for MoE layers whose runner needs local ids under EP | Merged 2026-10-20 ([e2e1a97](https://github.com/sgl-project/sglang/commit/e2e1a97fc3)) |
| [sglang#50352](https://github.com/sgl-project/sglang/pull/50352) | Add block-FP8 Triton GEMM configs for RTX PRO 6000 Server Edition (DeepSeek-V4.1-Flash dense shapes at TP4) | Merged 2026-12-02 ([842ce27](https://github.com/sgl-project/sglang/commit/842ce27fcc)) |
| [puget-docker-app-packs#12](https://github.com/Puget-Systems/puget-docker-app-packs/pull/12) | Run Team LLM menu entries 4 and 7 with CUDA graphs and prefix caching | Merged 2026-10-23 ([2c83929](https://github.com/Puget-Systems/puget-docker-app-packs/commit/2c83929a5c)) |
| [puget-docker-app-packs#15](https://github.com/Puget-Systems/puget-docker-app-packs/pull/15) | Run Team LLM menu entries 1, 2, 3, 6 and 8 with CUDA graphs and prefix caching | Merged 2026-10-27 ([92ea782](https://github.com/Puget-Systems/puget-docker-app-packs/commit/92ea78231a)) |
| [sglang#44448](https://github.com/sgl-project/sglang/pull/44448) | Stage custom all-reduce inputs through the registered buffer when expandable segments are on | Open, approved |
| [flashinfer#10150](https://github.com/flashinfer-ai/flashinfer/pull/10150) | Cap the PCIe IPC all-gather seed grid at TP4 and TP8 | Open, approved |
| [vllm#62110](https://github.com/vllm-project/vllm/pull/62110) | Evict loaded checkpoint shards from the page cache when the checkpoint exceeds RAM | Open |

## Layout

```
harness/            Rust CLI that rents, runs and tears down pods (src/), and the bash it runs on the pod (pod/)
issues/<kit>/       README (plan + results), harness.toml, optional setup.sh, hooks.sh, patches/
docs/runpod.md      RunPod setup and spend rules
```

## Running a kit

```
cargo install --path harness --locked
harness quote vllm-47990                 # GPU, $/hr, deadline, worst-case cost
harness budget set vllm-47990 <usd>
harness run vllm-47990                   # up, setup.sh, every variant, pull results, terminate
harness budget show vllm-47990
```

The harness needs `RUNPOD_API_KEY` in the environment and an SSH key registered with RunPod; see
[harness/README.md](harness/README.md) and [docs/runpod.md](docs/runpod.md). Every pod carries an on-pod watchdog
that terminates it at the deadline, and nothing rents without a budget. The ledger it keeps per kit
(`issues/<kit>/harness-ledger.json`) stays local.
