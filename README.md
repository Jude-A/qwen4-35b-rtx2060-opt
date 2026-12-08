# Qwen4-35B-A3B sur RTX 2060 Max-Q 6 Go (Optimisations `llama.cpp`)

Campagne d'optimisation matérielle et logicielle de **Qwen4-35B-A3B** (`GSQ-RCO IQ3_XXS`, MoE 35B / 3B actifs, 30 couches Gated DeltaNet + 10 couches QSA sparse) sur un portable **ROG Zephyrus G14** :

- **GPU** : NVIDIA RTX 2060 Max-Q **6 Go VRAM** (Turing `sm_75`, WDDM Windows 11)
- **CPU** : AMD Ryzen 9 4900HS (**8 cœurs / 16 threads**, Zen 2 AVX2)
- **RAM** : 24 Go DDR4-3200 (Flex Mode : 8 Go soudés + 16 Go SO-DIMM)
- **Base `llama.cpp`** : commit [`ef708d40d279b64536dc80cbdcd039ae28bbafda`](https://github.com/ggml-org/llama.cpp/commit/ef708d40d279b64536dc80cbdcd039ae28bbafda) (b12987)

## Résultats clés mesurés (`opt-full`, `GSQ-RCO IQ3_XXS`)

| Profil | Flags `llama-server` | VRAM libre en charge | Prefill | Décodage mesuré | Usage |
|---|---|---:|---:|---:|---|
| **73K Rapide** | `-np 1 -c 73728 -ub 1024 --moe-cache-mib 2048` | ~330 Mio | ~325 j/s | **25,8 j/s** court · **25,5 j/s** à 8K · **25,1 j/s** à 65K | Chat court / latence minimale |
| **128K Unifié (`standard`)** | `-np 2 -kvu -c 131072 -ub 1024 --moe-cache-mib 1536` | **418 Mio** | **303 j/s** | **~25 j/s** solo · **39,8 j/s** en `duo` (2 slots) | Quotidien + orchestrateur d'agents |
| **256K Équilibré** | `-np 1 -c 262144 -ub 512 --moe-cache-mib 896` | **260 Mio** | 220 j/s | **23,6 j/s** (8K) | Très long contexte fluide |
| **256K Prefill Rapide** | `-np 1 -c 262144 -ub 1024 --moe-cache-mib 640` | **276–291 Mio** | **305,5 j/s** | **22,2 j/s** (8K) · **18,87 j/s** à **250 000 jetons réels** | Ingestion massive + rappel validé (`SILEX-4827`) |

*(Détails complets et mesures A/B dans [RESULTATS-20261207-OPT.md](RESULTATS-20261207-OPT.md).)*

## Les deux optimisations retenues (`patches/`)

### 1. QSA sparse `kv_rows` en `q4_0` + déblocage 256K — [`patches/opt-qsa-kvrows.patch`](patches/opt-qsa-kvrows.patch)
- Remplace le masque dense `F16 [n_kv, n_tokens]` (jusqu'à **512 Mio** à 256K) par le passage direct des indices sélectionnés (`kv_rows [2304, n_tokens]` + masque compact `F16`) à `ggml_flash_attn_ext_rows`, activant `BEST_FATTN_KERNEL_VEC` sparse directement sur le KV `q4_0` en place (sans scanner tout le contexte ni déquantifier en F16). Désactivable via `LLAMA_QSA_KV_ROWS_DISABLE=1`.
- Active `auto_fkvr` pour `LLM_ARCH_QWEN4EXP` même en `-np 1`, et borne `st.n_new` à `min(n_pool_real, 512)` lors de `sched_reserve()`.
- **Gains mesurés** : compute buffer réduit de **−189 Mio** à 73K et **−599 Mio** à 256K ; **+46,8 %** en décodage à 65 536 jetons réels (`17,10 → 25,11 j/s`), et **250 000 jetons réels** sans pagination VRAM (`18,87 j/s`, 276 Mio libres).

### 2. Noyaux CPU AVX2 Zen 2 (`IQ3_S`, `IQ2_XS`) + GCC 13 `-march=znver2` — [`patches/opt-cpu-znver2-iq.patch`](patches/opt-cpu-znver2-iq.patch)
- Supprime les stalls Store-to-Load Forwarding (STLF, `union` YMM → pile → scalaire) dans `ggml_vec_dot_iq3_s_q8_K` et `ggml_vec_dot_iq2_xs_q8_K` (`ggml/src/ggml-cpu/arch/x86/quants.c`) avec calcul GPR direct, chargement `uint64_t` et déroulement ×4.
- Compilation de `ggml-cpu.dll` avec **GCC 13 `-O3 -march=znver2 -mtune=znver2`** et pool de threads natif GGML (`-DGGML_OPENMP=OFF`, indispensable sous MinGW/Windows).
- **Gains mesurés** : **−18 à −34 %** sur les micro-noyaux `IQ3_S`/`IQ2_XS`/`IQ2_S` (`test-backend-ops perf`), et **+2,1 à +2,8 %** bout-en-bout en A/B/B/A dans `llama-server` (`25,12 → 25,82 j/s`).

## Reproduire le build `opt-full`

```powershell
# 1. Cloner llama.cpp au commit de base et appliquer les deux patchs
git clone https://github.com/ggml-org/llama.cpp.git llama-opt
cd llama-opt
git checkout ef708d40d279b64536dc80cbdcd039ae28bbafda
git apply ..\patches\opt-qsa-kvrows.patch
git apply ..\patches\opt-cpu-znver2-iq.patch

# 2. Compiler llama.dll (MSVC 2022, backend dynamique compatible avec ggml-cuda.dll officiel CUDA 12.4)
cmake -B build-llama -G "Visual Studio 17 2022" -A x64 `
  -DGGML_BACKEND_DL=ON -DGGML_CPU=ON -DGGML_CUDA=OFF -DBUILD_SHARED_LIBS=ON
cmake --build build-llama --config Release --target llama -j

# 3. Compiler ggml-cpu.dll optimisé Zen 2 (MinGW GCC 13 UCRT, SANS OpenMP libgomp)
cmake -B build-cpu -G "MinGW Makefiles" `
  -DCMAKE_BUILD_TYPE=Release -DGGML_BACKEND_DL=ON -DGGML_NATIVE=OFF `
  -DGGML_OPENMP=OFF -DGGML_AVX2=ON -DGGML_FMA=ON -DGGML_F16C=ON `
  -DCMAKE_C_FLAGS="-O3 -march=znver2 -mtune=znver2" `
  -DCMAKE_CXX_FLAGS="-O3 -march=znver2 -mtune=znver2"
cmake --build build-cpu --target ggml-cpu test-backend-ops -j

# 4. Vérifier l'exactitude numérique des noyaux CPU modifiés
.\build-cpu\bin\test-backend-ops.exe test -o MUL_MAT --filter "type_a=iq3_s"
.\build-cpu\bin\test-backend-ops.exe test -o MUL_MAT --filter "type_a=iq2_xs"
```

Assembler ensuite dans un même dossier : la distribution CUDA 12.4 officielle de `llama.cpp` (`llama-server.exe`, `ggml.dll`, `ggml-base.dll`, `ggml-cuda.dll` + DLL CUDA), votre `llama.dll` (étape 2) et votre `ggml-cpu.dll` + DLL runtime MinGW (`libgcc_s_seh-1.dll`, `libstdc++-6.dll`, `libwinpthread-1.dll`) en supprimant les anciennes `ggml-cpu-*.dll`.

Un lanceur complet prêt à l'emploi est fourni dans [`scripts/Start-Qwen.ps1`](scripts/Start-Qwen.ps1) (adapter les chemins du modèle et du dossier runtime si nécessaire).

## Structure du dépôt

| Emplacement | Contenu |
|---|---|
| [`patches/`](patches/) | Patchs isolés (`opt-qsa-kvrows.patch`, `opt-cpu-znver2-iq.patch` et expérimentations antérieures) |
| [`scripts/`](scripts/) | Lanceur [`Start-Qwen.ps1`](scripts/Start-Qwen.ps1), bancs A/B (`banc.py`, `test_qsa_256k.py`), profilage CPU/GPU, mesure KLD |
| [`results/`](results/) | Mesures JSON/TXT/logs de toutes les campagnes (traces binaires `.nsys-rep`/`.sqlite`/`.kld` exclues de Git) |
| [`RESULTATS-20261207-OPT.md`](RESULTATS-20261207-OPT.md) | Synthèse finale des chantiers QSA 256K + CPU Zen 2 |
| [`REPRISE-PROJET.md`](REPRISE-PROJET.md) | Guide historique et chronologie complète de la campagne |
| Rapports détaillés | [`RAPPORT-QWEN4-RTX2060.md`](RAPPORT-QWEN4-RTX2060.md), [`CAMPAGNE-RTX2060.md`](CAMPAGNE-RTX2060.md), [`COMPARAISON-MODELES.md`](COMPARAISON-MODELES.md), [`PROFILAGE-CPU-GPU.md`](PROFILAGE-CPU-GPU.md), [`OPTIMISATIONS-20261206.md`](OPTIMISATIONS-20261206.md), [`RESULTATS-20261206-SOIR.md`](RESULTATS-20261206-SOIR.md) |
