# Résultats du 7 décembre 2026 (soir) — Chantiers 1 & 2 (QSA sparse `kv_rows` 256K + CPU AVX2 Zen 2)

Runtime assemblé et prêt à l'emploi : `downloads/opt-full/llama-cuda/` (DLL CUDA 12.4 officielle + notre `llama.dll` Chantier 1 + notre `ggml-cpu.dll` GCC 13 `-march=znver2` Chantier 2).
Worktree propre : `llama-opt/` (branche `opt-qsa-256k`, depuis `ef708d40`).
Patchs isolés : `patches/opt-qsa-kvrows.patch` et `patches/opt-cpu-znver2-iq.patch`.

## Chantier 1 — QSA sparse `kv_rows` en `q4_0` et déblocage du 256K

### Modifications (`patches/opt-qsa-kvrows.patch`)
1. `src/models/qwen4exp.cpp` / `src/models/models.h` : remplace le masque dense `F16 [n_kv, n_tokens]` (jusqu'à 512 Mio à 256K) par le passage direct des indices sélectionnés (`kv_rows [n_sel_pad, n_tokens]` + masque compact `F16 [n_sel_pad, n_tokens]`, `n_sel_pad = 2304`) via `ggml_flash_attn_ext_rows`. Cela active `BEST_FATTN_KERNEL_VEC` sparse directement sur le KV `q4_0` en place (sans scanner tout le contexte ni convertir K/V en F16). Désactivable à la volée via `LLAMA_QSA_KV_ROWS_DISABLE=1`.
2. `src/llama-context.cpp` : active `auto_fkvr` pour `LLM_ARCH_QWEN4EXP` même en mode `-np 1` (`solo`).
3. `src/llama-memory-hybrid-idx.cpp` : borne `st.n_new` à `min(n_pool_real, 512)` lors de `sched_reserve()`.

### Mesures — Comparaison Dense vs `kv_rows` à 73K (`results/qsa-kvrows-20261207T221010`)
Configuration : `GSQ-RCO IQ3_XXS`, `-c 73728 -ub 1024 -ctk q4_0 -ctv q4_0 --moe-cache-mib 2048 --moe-cache-cpu-share 0.95`.

| Mesure | Dense (original) | Sparse `kv_rows` | Écart |
|---|---:|---:|---:|
| Compute buffer CUDA0 (`llama-server`) | 572,95 Mio | **384,11 Mio** | **−188,8 Mio** |
| VRAM libre en cours de 65K | 149 Mio | **332 Mio** | **+183 Mio** |
| Décodage à 8 192 jetons réels | 22,43 j/s | **23,08 j/s** | +2,9 % |
| **Décodage à 65 536 jetons réels** | **17,10 j/s** | **25,11 j/s** | **+46,8 %** |
| Prefill 65K | 194,8 s (336 j/s) | 202,6 s (323 j/s) | −3,9 % |
| Rappel `SILEX-4827` | True | True | — |

### Mesures — Compute buffer à 262 144 tokens (`llama-completion -v`)
- `-ub 1024` : `1 620,57 Mio` → **`1 021,99 Mio`** (−599 Mio)
- `-ub 512` : `1 089,77 Mio` → **`510,99 Mio`** (−579 Mio)
- Dans `llama-server` (`n_outputs = 1`) : **`590,39 Mio`** en `-ub 1024`, **`316,18 Mio`** en `-ub 512`.

## Chantier 2 — Noyaux CPU AVX2 Zen 2 + compilation GCC 13 `-march=znver2`

### Modifications (`patches/opt-cpu-znver2-iq.patch`)
- `ggml/src/ggml-cpu/arch/x86/quants.c` :
  - `ggml_vec_dot_iq3_s_q8_K` : suppression du `union` YMM→pile→scalaire qui provoquait des stalls Store-to-Load Forwarding (STLF) sur Zen 2 ; chargement `uint64_t` de `qs`, calcul des indices 9 bits directement en registres GPR, déroulement ×4.
  - `ggml_vec_dot_iq2_xs_q8_K` : suppression du même stall STLF (`aux_gindex` écrit en YMM sur la pile puis relu en 16 `uint16_t`).
- Compilation de `ggml-cpu.dll` avec **GCC 13.2.0 `-O3 -march=znver2 -mtune=znver2` + pool de threads natif GGML (`GGML_OPENMP=OFF`)** (le `libgomp` MinGW pénalisait fortement les barrières sous Windows).

### Micro-banc `test-backend-ops perf` (256 experts, 8 actifs, n=1)
| Format | Avant (MSVC) | Après (GCC 13 `-march=znver2` + fix STLF) | Gain |
|---|---:|---:|---:|
| `IQ3_S` gate/up (2048→512) | 433–457 µs | **387,5 µs** | −11 à −15 % |
| `IQ3_S` down (512→2048) | 328–361 µs | **268,8 µs** | **−18 à −26 %** |
| `IQ2_XS` gate/up (2048→512) | 270 µs | **177,0 µs** | **−34,4 %** |
| `IQ2_XS` down (512→2048) | 227 µs | **175,2 µs** | **−22,8 %** |
| `IQ2_S` gate/up (2048→512) | 288 µs | **210,8 µs** | **−26,8 %** |

### A/B/B/A en production dans `llama-server` (`results/cpu-znver2-ab-20261207T214723Z`)
`QSA` (`downloads/opt-qsa`, Clang officiel `ggml-cpu-haswell.dll`) vs `FULL` (`downloads/opt-full`, notre GCC 13 `-march=znver2`), 73K, cache MoE 2 048 Mio, 512 jetons × 2 + 8K :
- Court : **25,82 vs 25,12 j/s (+2,8 %)** (gagnant sur chaque paire : `25,94 / 25,71` vs `24,87 / 25,38`).
- Décodage 8K : **25,51 vs 24,99 j/s (+2,1 %)** (`25,59 / 25,42` vs `25,22 / 24,75`).
- Prefill 8K : identique (`25,38 s` vs `25,34 s`).

## Profils validés sur `downloads/opt-full` (RTX 2060 Max-Q 6 Go, GSQ-RCO IQ3_XXS)

| Profil | Flags clés | VRAM libre en charge | Prefill | Décodage mesuré | Rappel |
|---|---|---:|---:|---:|---|
| **73K Rapide** | `-c 73728 -ub 1024 --moe-cache-mib 2048` | ~330 Mio | ~325 j/s | **25,8 j/s** court · **25,5 j/s** à 8K · **~25,1+ j/s** à 65K | True |
| **128K Quotidien** | `-c 131072 -ub 1024 --moe-cache-mib 1536` | **418 Mio** | **303 j/s** | ~23–25 j/s | True |
| **256K Équilibré** | `-c 262144 -ub 512 --moe-cache-mib 896` | **260 Mio** | 220 j/s | **23,6 j/s** (8K) | True |
| **256K Prefill Rapide** | `-c 262144 -ub 1024 --moe-cache-mib 640` | **276–291 Mio** | **305,5 j/s** (250K !) | **22,2 j/s** (8K) · **18,87 j/s** à **250 000 jetons réels** | **True** |

Validation 250 000 tokens réels : `results/qsa-kvrows-20261207T225644/results.json` (prefill 818,4 s à 305,5 j/s, décodage 18,87 j/s, 276 Mio de VRAM libre, rappel exact `SILEX-4827` + analyse structurelle cohérente).
