# NCX dual-GPU DMTP-5 test branch

This is an experimental test branch for placing the NemoChonk target on CUDA device 0 and its native DMTP-5 sidecar on CUDA device 1. It is not a submitted PR and is not merged upstream.

Base commit: `69332f62ec804194c8c32070e49c8bf4610a96a8`.

## Scope

- Device 0 runs the Compact target, verification, logits, greedy argmax, and the proxy head.
- Device 1 runs the DMTP-5 block and all 512 draft experts.
- Cross-card hidden transfer uses pinned host staging; P2P is not required.
- The test configuration uses local draft-token embedding on device 1 and the proxy head on device 0.
- Later experimental paths (remote proxy, pipeline carry, LoRA, cold-peer, CPU experts, and chunked pinned allocation) are disabled by the commands below.

Validated locally on RTX 3080 20 GB + RTX 3070 8 GB, Windows, CUDA 13.3, MSVC 2022, Ninja, and `sm_86`. The second hardware target is RTX 3080 20 GB + RTX 3070 Ti.

## Build

Use an x64 MSVC 2022 environment. Adjust `vcvars64.bat` if your Visual Studio installation differs.

```bat
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
cmake -S engine\src\nemochonk -B build-ncx-dual -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=86
cmake --build build-ncx-dual --target ncx -j 4
```

## Run the correctness and speed check

Replace the two model paths with your local files. The supplied prompt JSON contains one 17-token input.

```bat
set NCX_MTP_DEPTH=3
set NCX_MTP_HOT_EXPERTS=512
set NCX_MTP_VERIFY_OVERLAP=1
set NCX_SPEC_MTPGATE=1.0
set NCX_SPEC_PROBE=8
set NCX_MTP_REMOTE_PROXY=0
set NCX_MTP_PIPELINE=0
set NCX_MTP_LORA=0
set NCX_PEER_POOL_COLD=0
set NCX_SPEC_CPU=0
set NCX_PIN_CHUNK_MIB=
set NCX_PROF=
set NCX_MTP_DEBUG=

build-ncx-dual\ncx.exe spec2 ^
  --model "C:\path\NemoChonk-Nano-95B-A7B-Compact.strata" ^
  --dmtp5 "C:\path\NemoChonk-Nano-95B-A7B-DMTP5.strata" ^
  --mtp-device 1 ^
  --prompts "engine\src\nemochonk\ncx\ncx_dual_mtp_test_prompts.json" ^
  --gen 99 ^
  --out result.json > verification.log 2>&1
```

Run the same command twice without changing the configuration. `NCX_PIN_CHUNK_MIB` must be unset, not set to `0`.

## What to report

Please provide:

1. GPU model names, Windows version, NVIDIA driver, and CUDA version.
2. Both runs' `plain` and `spec` tok/s values, not only the best run.
3. The `identical YES (prefix 99/99)` result. Exact greedy equality is required.
4. `verification.log` and `result.json` from the latest run.
5. The load lines showing `512/512 experts` and `local-head=off` if testing needs diagnosis.

For reference only, the local short-prompt path reached a historical peak of 104.0 tok/s. The independently frozen package was revalidated at 102.6 tok/s with 99/99 greedy equality. Six-prompt, 256-token generation was approximately 44–45 tok/s, so 100 tok/s is not claimed as a general or guaranteed result.
