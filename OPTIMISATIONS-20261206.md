# Experts CPU, fusion GPU et marge VRAM — 6 décembre 2026

## État du chat

Le serveur de chat du port 8081 conserve son réglage validé : Qwen4‑35B‑A3B IQ2_XXS, llama.cpp b12987 (`ef708d40d`), `-ncmoe 36`, cache GPU MoE de 1 024 Mio, 12 threads, part CPU de 0,95, KV q8_0 et contexte configuré à 73 728. Aucun binaire expérimental n'a été activé sur ce port.

## 1. Profilage des experts CPU

La source locale du même commit est dans `llama-src/`. Le patch conditionnel `GGML_MOE_PROFILE` dans `ggml/src/ggml-cpu/ggml-cpu.c` mesure séparément conversion du vecteur, routage, attente à la barrière de routage, calcul des experts, mise à l'échelle et temps cumulé des barrières OpenMP. Les compteurs sont des temps additionnés sur les threads, pas des durées de décodage. Ils sont désactivés dans une compilation normale. Le backend instrumenté a été compilé en Release avec MSVC et OpenMP, puis chargé par le serveur CUDA précompilé du même commit sur le port 8091.

Sur les snapshots de 4 096 à 36 864 appels, le calcul des experts cumule 33,47 s, soit **93,6 % des cinq étapes instrumentées**. La barrière de routage cumule 1,76 s (4,9 %), la conversion 0,40 s (1,1 %), le routage 0,11 s (0,3 %) et la mise à l'échelle 0,02 s. Toutes les barrières OpenMP du backend CPU cumulent 10,41 s sur cette fenêtre, mais ce chiffre inclut les autres opérations du graphe et ne s'ajoute pas aux cinq étapes. La piste CPU prioritaire est donc le noyau de multiplication des experts, pas le routage. Le serveur profilé a produit 25,14 et 25,41 jetons/s sur les deux prompts courts ; l'instrumentation n'est pas un gain de performance.

Sources : `results/experts-20261206T110628Z/server.log`, `analyse.json`, `code.json`. Compilation ciblée réussie : `llama-src/build-profile-cpu.cmd` ; `git diff --check` réussi.

## 2. Petits noyaux GPU

La trace Nsight existante contient environ 2 631 noyaux par jeton. L'analyse des noms complets montre **7 697 occurrences de `scale_f32 → SiLU`** dans 95 pas de décodage, soit 81 par jeton, sur le même flux GPU. Le backend fusionne déjà plusieurs autres motifs, notamment `scale → tanh → scale`, mais pas cette paire simple. Un patch expérimental ajoute un noyau `scale_silu_f32` pour les tenseurs F32 contigus, ainsi qu'une garde qui exige `SCALE → UNARY(SiLU)` et la compatibilité des dépendances du graphe avant d'écarter le nœud intermédiaire. Il est dans `llama-src/ggml/src/ggml-cuda/{scale.cu,scale.cuh,fusion.cu}`.

**Le patch GPU n'est pas validé et n'est pas activé.** Les Build Tools Visual Studio 2022 ont permis de compiler le témoin et la variante avec CUDA 13.0 pour `sm_75`. Leurs binaires sont dans `downloads/ab-temoin/llama-cuda/` et `downloads/ab-fusion/llama-cuda/` ; seule `ggml-cuda.dll` diffère. L'A/B ultérieur sur deux prompts de 512 jetons, dans l'ordre témoin/fusion/fusion/témoin, a donné 26,14 et 26,88 jetons/s pour le témoin, 27,22 et 27,05 pour la variante. Les sorties gloutonnes étaient identiques. La trace de la variante (`results/fusion-trace-fusion-20261206T161952Z/`) compte environ 2 601 noyaux par pas, mais **aucun `scale_silu_f32`** : le patch n'a pas été utilisé. L'écart de débit ne démontre aucun gain. Voir `results/fusion-ab-20261206T161528Z/`.

Le graphe Qwen4 contient `scale → SiLU` dans `build_hc_mix`, mais la branche avec injection intercale une vue entre les deux et le matcher exige deux nœuds GGML consécutifs, F32 et contigus. La trace CUDA seule ne permet pas de déterminer quelle garde rejette les autres cas. Pour reprendre cette piste, instrumenter les rejets du matcher, établir un motif réellement fusionnable, puis vérifier sa présence dans une trace avant un nouvel A/B. Le code témoin propre est dans `llama-baseline/`, le patch CPU/GPU dans `llama-src/`, et le patch GPU isolé dans `patches/gpu-fusion.patch`. `scripts/executer_fusion_ab.py` n'a jamais été exécuté ni validé.

## 3. Placement MoE et cache GPU

Tous les essais utilisent le même GGUF, 73 728 jetons configurés, KV q8_0, Flash Attention, 12 threads, part CPU 0,95 et le port 8091. Les scripts sont `scripts/balayer_placement_cache.py`, `scripts/valider_placement_cache.py` et `scripts/valider_long_cache.py` ; les résultats bruts sont sous `results/placement-*`.

| Placement/cache | Débit sur 2 × 512 jetons | VRAM libre | Comparaison |
|---|---:|---:|---|
| 36 couches CPU / 1 024 Mio (témoin encadrant) | 25,65 puis 26,85 jetons/s | 127–167 Mio | Profil actif |
| 38 couches CPU / 768 Mio | 25,25 jetons/s | 950 Mio | Environ 3,8 % plus lent, 803 Mio supplémentaires |
| 37 couches CPU / 896 Mio | 25,60 jetons/s | 550 Mio | Environ 5,5 % plus lent que ses deux témoins (26,93 et 27,23) |

Le premier tri à 160 jetons donnait 24,56 jetons/s et 885 Mio libres pour 38/768, contre 25,16 puis 24,27 jetons/s et 153 puis 144 Mio pour 36/1024. Le résultat varie assez pour justifier les sorties de 512 jetons encadrées.

Avec un préfixe **réel de 8 192 jetons**, 38/768 rappelle correctement `SILEX-4827`, ne tronque pas l'entrée et réutilise 8 188 jetons au tour suivant. Son préremplissage prend 40,62 s et son décodage 24,21 jetons/s, avec 969 Mio de VRAM libre. Le chat actif mesuré antérieurement sur le même document obtenait 38,00 s et 26,55 jetons/s. Le ralentissement de décodage est donc d'environ **8,8 %** dans ce cas. Le gain de marge VRAM est réel, mais la condition de conserver le débit n'est pas satisfaite : le réglage actif reste 36/1024.

La prochaine optimisation utile du moteur est le calcul matriciel des experts CPU. Cette première fusion GPU ne doit pas être activée : son noyau ne s'exécute pas.
