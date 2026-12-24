# NCX Dual-GPU Peer-Pool Direct + Lossless Non-Greedy Speculative Sampling

This branch adds two opt-in/lossless improvements to Strata's NemoChonk `ncx` engine for asymmetric dual-GPU setups (validated on **RTX 3080 20GB + RTX 3070 8GB** on Windows 11, CUDA 13.3, MSVC 2022, `sm_86`, 32 GB DDR5-4800):

1. **`NCX_PEER_POOL_DIRECT=1` (`engine/src/nemochonk/ncx/ncx_peer.cu`)**
   - Enables the existing mapped-pinned mailbox + single per-token `cudaGraphLaunch` path on GPU 1 in `--peer-pool` mode (previously disabled via `direct_ = !pool;`).
   - Eliminates per-layer host-staged CUDA events and `cudaMemcpyAsync` round-trips across the 28 MoE layers (non-P2P, WDDM-safe via system-scope acquire/release flags).
   - GPU 1 only stores back the pairs it actually owns (`d_tab1_[ids[p]].base != nullptr`).
   - Safe ordering: `dispatch()` writes `ids + latent` and sets `in_flag` *before* `run_moe_pool()` synchronizes for GPU 0 classification; `finish()` spins on `out_flag` *after* GPU 0 completes its own experts, mixer, and shared expert.
   - Default behavior is unchanged when `NCX_PEER_POOL_DIRECT` is unset or `0`.

2. **Lossless speculative sampling for `temperature > 0` (`engine/src/nemochonk/ncx/ncx_spec2.inc`, `ncx_serve.inc`)**
   - Removes the `temp <= 0.f` restriction on `Spec2` in `serve` mode by adding exact rejection sampling (`Leviathan et al., 2023`, point-proposal special case) matching `ncx_sample`'s `top_k`, `temp`, `min_p`, and `top_p` filtering.
   - Accepts draft token `d` with probability `p(d)`; on rejection, resamples from the exact residual distribution `p(x) / (1 - p(d))` for `x != d`, so the output token marginal distribution equals `p(x)` identically.
   - Copies logits rows lazily (stops D2H copy on first rejection) and reuses the sort index buffer across calls.
   - `temperature <= 0` keeps the exact original greedy path with zero overhead; `mtp_pipeline` carry stays greedy-only.

## Architecture & Placement (Validated Setup)

- **GPU 0 (RTX 3080 20 GB, PCIe 4.0 x16)**: Trunk (4.33 GiB), 128K elastic KV (`--ctx 131072`), **5,874–6,031 hottest routed experts** (~12.11–12.46 GiB), and **DMTP-5 drafter** (`NCX_MTP_HOT_EXPERTS=256`, 0.74 GiB).
- **GPU 1 (RTX 3070 8 GB, PCIe 4.0 x4)**: **2,420 peer routed experts** (6.37 GiB), executed inside one `cudaGraphLaunch` per token.
- **Host RAM (32 GB DDR5-4800)**: `--ram-gib 12` chunked pinned RAM (`NCX_PIN_CHUNK_MIB=512`, `NCX_RAM_KEEP_GIB=4`) + pageable overflow (~6 GiB), preventing Windows pagefile/SSD thrashing.
- **Total VRAM residency**: ~58%–59% of all 14,336 routed experts in VRAM, zero SSD reads during decode.

## Hardware & Software Tested

- **GPUs**: NVIDIA GeForce RTX 3080 20 GB (device 0, PCIe 4.0 x16) + RTX 3070 8 GB (device 1, PCIe 4.0 x4)
- **CPU / RAM**: Intel Core i5-13600KF (14 cores) / 32 GB DDR5-4800
- **OS / Toolchain**: Windows 11, NVIDIA Driver `616.92`, CUDA `13.3`, MSVC 2022 (`v17.14.41`), Ninja, `-DCMAKE_CUDA_ARCHITECTURES=86`
- **Model**: `NemoChonk-Nano-95B-A7B-Compact.strata` (35.53 GiB) + `NemoChonk-Nano-95B-A7B-DMTP5.strata` (1.00 GiB)

## Measured Performance

### 1. 6-prompt standard benchmark (`spec2`, `--ctx 131072`, `--gen 256`, greedy parity)

| Configuration | plain tok/s | spec TOTAL tok/s | hello | moe | code | prose | agentcode | derailleur | Identical |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Previous dual-GPU (`--mtp-device 1`) | 40.9 | 45.1 | 100.4 | 38.9 | 40.9 | 48.9 | 43.6 | 45.7 | 6/6 |
| `peer-pool` (default `tmax=2048`) | 41.5 | 72.9 | 125.9 | 63.7 | 75.2 | 74.6 | 77.0 | 64.8 | 6/6 |
| `peer-pool` + `tmax=256` + `pin_chunk=512` + `cpu=8` + `h=256` | 54.2 | 96.2 | 116.9 | 93.0 | 100.7 | 90.0 | 99.9 | 91.7 | 6/6 |
| **`+ NCX_PEER_POOL_DIRECT=1` (`h=256, d=3, ctx=131072`)** | **65.1 (+20.1%)** | **105.0 (+9.1%)** | **133.1** | **101.1** | **109.3** | **100.9** | **103.9** | **101.9** | **6/6** |

Window cost (`spec2`):
- Before `NCX_PEER_POOL_DIRECT=1`: `T1=16.31 ms`, `T2=15.10 ms`, `T4=25.33 ms`, `T5=32.08 ms`, `T7=33.73 ms`
- After `NCX_PEER_POOL_DIRECT=1`: `T1=13.17 ms`, `T2=14.05 ms`, `T4=19.18 ms`, `T5=18.66 ms`, `T7=19.33 ms`

### 2. Real HTTP API end-to-end (513-token Chinese logic puzzle, `--ctx 131072`, `1,024` output tokens, `reasoning_effort=high`, `top_p=0.95`)

| `temperature` | Before (no spec sampling / RAM thrash) | After (`NCX_PEER_POOL_DIRECT=1` + rejection sampling) | Draft acceptance | Wall time |
|---:|---:|---:|---:|---:|
| `0.0` | 40.5 tok/s (thrashing) / 95.9 tok/s (RAM fixed) | **103.1 tok/s** | 434/809 (53.6%) | 11.60 s |
| `0.6` | ~59.2 tok/s (MTP disabled) | **92.3 tok/s** | 457/899 (50.8%) | 12.45 s |
| `1.0` | ~59.2 tok/s (MTP disabled) | **93.3 tok/s** | 424/769 (55.1%) | 12.22 s |

## Build (Windows, MSVC 2022 + CUDA)

```bat
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
cmake -S engine\src\nemochonk -B build-ncx-runtime -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=86 -DCMAKE_CUDA_FLAGS=-DCCCL_IGNORE_MSVC_TRADITIONAL_PREPROCESSOR_WARNING
cmake --build build-ncx-runtime --target ncx --parallel 4
```

Output: `build-ncx-runtime\ncx.exe`.

## Verification

### 1. Greedy parity & 6-prompt benchmark (`spec2`)

```bat
set NCX_PEER_POOL_DIRECT=1
set NCX_MTP_DEPTH=3
set NCX_MTP_HOT_EXPERTS=256
set NCX_MTP_VERIFY_OVERLAP=1
set NCX_PIN_CHUNK_MIB=512
set NCX_RAM_KEEP_GIB=4
set NCX_POOL_HEAT=1
set NCX_SPEC_MTPGATE=1.0
set NCX_SPEC_PROBE=8
set NCX_MTP_REMOTE_PROXY=0
set NCX_MTP_PIPELINE=0
set NCX_MTP_LORA=0
set NCX_PEER_POOL_COLD=0
set NCX_SPEC_CPU=0

build-ncx-runtime\ncx.exe spec2 ^
  --model "C:\path\NemoChonk-Nano-95B-A7B-Compact.strata" ^
  --dmtp5 "C:\path\NemoChonk-Nano-95B-A7B-DMTP5.strata" ^
  --peer-device 1 --peer-pool --cpu-experts 8 --tmax 256 --ctx 131072 ^
  --prompts "C:\path\mtp-performance-prompts.json" ^
  --gen 256 --out peer_direct_result.json
```

Expected:
- `outputs identical for 6 of 6 prompts` (exact greedy match).
- `plain` ~65 tok/s, `spec TOTAL` ~105 tok/s on RTX 3080 20 GB + RTX 3070 8 GB.

### 2. Cleanliness check

```bat
git diff --check
python tools/check_no_ggml.py --sources
```

### 3. OpenAI-compatible API server config (`serve`)

Example `ncx-peer-pool-fast.json`:

```json
{
  "exe": "C:/path/to/ncx.exe",
  "args": [
    "serve",
    "--model", "C:/path/NemoChonk-Nano-95B-A7B-Compact.strata",
    "--peer-device", "1",
    "--peer-pool",
    "--cpu-experts", "8",
    "--tmax", "256",
    "--ctx", "131072",
    "--spec", "1",
    "--ram-gib", "12"
  ],
  "user_args": ["--ram-gib", "12"],
  "gpu": [0, 1],
  "nemochonk_dmtp5": "C:/path/NemoChonk-Nano-95B-A7B-DMTP5.strata",
  "cwd": "C:/path/to",
  "tokenizer": "C:/path/tokenizer",
  "arch": "nemochonk",
  "backend": "cuda",
  "env": {
    "NCX_PEER_POOL_DIRECT": "1",
    "NCX_MTP_DEPTH": "3",
    "NCX_MTP_HOT_EXPERTS": "256",
    "NCX_MTP_VERIFY_OVERLAP": "1",
    "NCX_PIN_CHUNK_MIB": "512",
    "NCX_RAM_KEEP_GIB": "4",
    "NCX_POOL_HEAT": "1",
    "NCX_SPEC_MTPGATE": "1.0",
    "NCX_SPEC_PROBE": "8",
    "NCX_MTP_REMOTE_PROXY": "0",
    "NCX_MTP_PIPELINE": "0",
    "NCX_MTP_LORA": "0",
    "NCX_PEER_POOL_COLD": "0",
    "NCX_SPEC_CPU": "0"
  }
}
```

Launch from `terminal/`:

```bat
python -u -m serve.server --engine strata --config ncx-peer-pool-fast.json --host 127.0.0.1 --port 8095
```

Check `MTP_STATS` in the engine log for `temperature = 0.0`, `0.6`, and `1.0` requests to confirm speculative sampling is active across all temperatures.

## Notes

- `"gpu": [0, 1]` is required in `serve` config so both CUDA devices are visible to `ncx.exe`.
- Setting `--ram-gib 12` in both `args` and `user_args` prevents `serve` from auto-sizing RAM to ~20+ GiB on 32 GB Windows systems (which causes pagefile thrashing). Lower to `10` if many background apps are open.
- `NCX_PEER_POOL_DIRECT=1` is opt-in and only verified on Windows CUDA `sm_86` (RTX 3080 20 GB + RTX 3070 8 GB).
