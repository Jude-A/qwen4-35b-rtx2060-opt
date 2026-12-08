# Qwen4-35B-A3B on RTX 2060 Max-Q 6 GB (`llama.cpp` Optimizations)

Hardware and kernel optimization campaign for running **Qwen4-35B-A3B** (`GSQ-RCO IQ3_XXS`, MoE 35B total / 3B active, 30 Gated DeltaNet layers + 10 QSA sparse attention layers) up to **256K context** on a **ROG Zephyrus G14** laptop:

- **GPU**: NVIDIA RTX 2060 Max-Q **6 GB VRAM** (Turing `sm_75`, Windows 11 WDDM)
- **CPU**: AMD Ryzen 9 4900HS (**8 cores / 16 threads**, Zen 2 AVX2)
- **RAM**: 24 GB DDR4-3200 (Flex Mode: 8 GB soldered + 16 GB SO-DIMM)
- **Base `llama.cpp` commit**: [`ef708d40d279b64536dc80cbdcd039ae28bbafda`](https://github.com/ggml-org/llama.cpp/commit/ef708d40d279b64536dc80cbdcd039ae28bbafda) (b12987)

## Verified Benchmark Results (`opt-full`, `GSQ-RCO IQ3_XXS`)

| Profile | `llama-server` flags | Free VRAM under load | Prefill | Measured decode | Use case |
|---|---|---:|---:|---:|---|
| **73K Fast** | `-np 1 -c 73728 -ub 1024 --moe-cache-mib 2048` | ~330 MiB | ~325 t/s | **25.8 t/s** short · **25.5 t/s** at 8K · **25.1 t/s** at 65K | Lowest-latency chat |
| **128K Unified (`standard`)** | `-np 2 -kvu -c 131072 -ub 1024 --moe-cache-mib 1536` | **418 MiB** | **303 t/s** | **~25 t/s** solo · **39.8 t/s** combined (`duo`, 2 slots) | Daily driver & parallel local agents |
| **256K Balanced** | `-np 1 -c 262144 -ub 512 --moe-cache-mib 896` | **260 MiB** | 220 t/s | **23.6 t/s** (8K) | Smooth ultra-long context |
| **256K Fast-Prefill** | `-np 1 -c 262144 -ub 1024 --moe-cache-mib 640` | **276–291 MiB** | **305.5 t/s** | **22.2 t/s** (8K) · **18.87 t/s** at **250,000 real tokens** | Full-context ingestion + exact needle recall (`SILEX-4827`) |

*(Full A/B measurements and methodology in [RESULTATS-20261207-OPT.md](RESULTATS-20261207-OPT.md).)*

## Key Optimizations (`patches/`)

### 1. QSA Sparse `kv_rows` in `q4_0` + 256K Unlock — [`patches/opt-qsa-kvrows.patch`](patches/opt-qsa-kvrows.patch)
- Replaces the dense `F16 [n_kv, n_tokens]` QSA attention mask (up to **512 MiB** at 256K) with compacted selected row indices (`kv_rows [2304, n_tokens]` + compact `F16` mask) passed directly to `ggml_flash_attn_ext_rows`, routing `q4_0` KV cache directly to sparse `BEST_FATTN_KERNEL_VEC` without scanning the full context or dequantizing K/V to F16. Runtime toggle: `LLAMA_QSA_KV_ROWS_DISABLE=1`.
- Enables `auto_fkvr` for `LLM_ARCH_QWEN4EXP` even in `-np 1` mode, and caps `st.n_new` to `min(n_pool_real, 512)` during `sched_reserve()`.
- **Measured impact**: CUDA compute buffer cut by **−189 MiB** at 73K and **−599 MiB** at 256K; **+46.8%** real decode speedup at 65,536 tokens (`17.10 → 25.11 t/s`); unlocks **250,000 real tokens** with zero VRAM paging (**18.87 t/s**, 276 MiB free).

### 2. Zen 2 AVX2 CPU Kernels (`IQ3_S`, `IQ2_XS`) + GCC 13 `-march=znver2` — [`patches/opt-cpu-znver2-iq.patch`](patches/opt-cpu-znver2-iq.patch)
- Eliminates Store-to-Load Forwarding (STLF) stalls (`union` YMM → stack → scalar reads) in `ggml_vec_dot_iq3_s_q8_K` and `ggml_vec_dot_iq2_xs_q8_K` (`ggml/src/ggml-cpu/arch/x86/quants.c`) using direct GPR 9-bit index extraction, `uint64_t` loads, and `×4` unrolling.
- Builds `ggml-cpu.dll` with **GCC 13 `-O3 -march=znver2 -mtune=znver2`** and the native GGML threadpool (`-DGGML_OPENMP=OFF`, avoiding MinGW `libgomp` barrier overhead on Windows).
- **Measured impact**: **−18% to −34%** latency on `IQ3_S`/`IQ2_XS`/`IQ2_S` micro-benchmarks (`test-backend-ops perf`), and **+2.1% to +2.8%** end-to-end A/B/B/A speedup in `llama-server` (`25.12 → 25.82 t/s`).

## Reproducing the `opt-full` Build (Windows)

```powershell
# 1. Clone llama.cpp at the base commit and apply both patches
git clone https://github.com/ggml-org/llama.cpp.git llama-opt
cd llama-opt
git checkout ef708d40d279b64536dc80cbdcd039ae28bbafda
git apply ..\patches\opt-qsa-kvrows.patch
git apply ..\patches\opt-cpu-znver2-iq.patch

# 2. Build llama.dll (MSVC 2022, dynamic backend compatible with official CUDA 12.4 ggml-cuda.dll)
cmake -B build-llama -G "Visual Studio 17 2022" -A x64 `
  -DGGML_BACKEND_DL=ON -DGGML_CPU=ON -DGGML_CUDA=OFF -DBUILD_SHARED_LIBS=ON
cmake --build build-llama --config Release --target llama -j

# 3. Build Zen 2 optimized ggml-cpu.dll (MinGW GCC 13 UCRT, native GGML threadpool)
cmake -B build-cpu -G "MinGW Makefiles" `
  -DCMAKE_BUILD_TYPE=Release -DGGML_BACKEND_DL=ON -DGGML_NATIVE=OFF `
  -DGGML_OPENMP=OFF -DGGML_AVX2=ON -DGGML_FMA=ON -DGGML_F16C=ON `
  -DCMAKE_C_FLAGS="-O3 -march=znver2 -mtune=znver2" `
  -DCMAKE_CXX_FLAGS="-O3 -march=znver2 -mtune=znver2"
cmake --build build-cpu --target ggml-cpu test-backend-ops -j

# 4. Verify numerical correctness of modified CPU kernels
.\build-cpu\bin\test-backend-ops.exe test -o MUL_MAT --filter "type_a=iq3_s"
.\build-cpu\bin\test-backend-ops.exe test -o MUL_MAT --filter "type_a=iq2_xs"
```

Assemble the final runtime folder by taking the official `llama.cpp` CUDA 12.4 Windows release (`llama-server.exe`, `ggml.dll`, `ggml-base.dll`, `ggml-cuda.dll` + CUDA runtime DLLs), replacing `llama.dll` with the one from step 2, and replacing the stock `ggml-cpu-*.dll` with your `ggml-cpu.dll` + MinGW UCRT runtime DLLs (`libgcc_s_seh-1.dll`, `libstdc++-6.dll`, `libwinpthread-1.dll`).

A ready-to-use launcher with automatic MoE cache sizing per context length is included in [`scripts/Start-Qwen.ps1`](scripts/Start-Qwen.ps1) (adjust model and runtime paths for your machine).

## Repository Layout

| Path | Description |
|---|---|
| [`patches/`](patches/) | Clean isolated patches (`opt-qsa-kvrows.patch`, `opt-cpu-znver2-iq.patch`, and earlier experiments) |
| [`scripts/`](scripts/) | Launcher [`Start-Qwen.ps1`](scripts/Start-Qwen.ps1), A/B benchmarks (`banc.py`, `test_qsa_256k.py`), CPU/GPU profilers, KLD tools |
| [`results/`](results/) | JSON/TXT/log measurements across campaigns (large `.nsys-rep`/`.sqlite`/`.kld` binaries excluded) |
| [`RESULTATS-20261207-OPT.md`](RESULTATS-20261207-OPT.md) | Final synthesis of QSA 256K + Zen 2 AVX2 optimizations *(French)* |
| [`REPRISE-PROJET.md`](REPRISE-PROJET.md) | Campaign timeline and historical benchmark guide *(French)* |
| Detailed reports *(French)* | [`RAPPORT-QWEN4-RTX2060.md`](RAPPORT-QWEN4-RTX2060.md), [`CAMPAGNE-RTX2060.md`](CAMPAGNE-RTX2060.md), [`COMPARAISON-MODELES.md`](COMPARAISON-MODELES.md), [`PROFILAGE-CPU-GPU.md`](PROFILAGE-CPU-GPU.md), [`OPTIMISATIONS-20261206.md`](OPTIMISATIONS-20261206.md), [`RESULTATS-20261206-SOIR.md`](RESULTATS-20261206-SOIR.md) |
