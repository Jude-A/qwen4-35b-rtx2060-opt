# Résultats du 6 décembre 2026 (soir) — phases 0, 1 et 2

Machine sur secteur, G-Helper en Turbo, applis accélérées par la RTX fermées. Témoin validé à 27,3 jetons/s en court, 26,3 à 8 K et 40 s de préremplissage de 8 K, au niveau des mesures de Codex. Deux séries antérieures sont **invalides** et ne doivent pas être citées : `prefill-tri-20261206T171153Z` (écrans et applis qui chargeaient la RTX) et la première `temoin-env` (PC sur batterie, 9 jetons/s).

## Phase 1 — préremplissage (mesuré)

| Réglage (IQ2_XXS, 36 couches d'experts CPU, cache 1 024 Mio) | Préremplissage 8 K | Génération à 8 K | VRAM libre |
|---|---:|---:|---:|
| Témoin `-ub 256`, KV q8_0 | 37,9–41,3 s | 25,3–26,0 | 213–343 Mio |
| `-ub 1024`, KV q8_0 | 20,6 s | 26,3 | ~94 Mio (trop juste) |
| `-ub 1024`, cache 896 Mio | 18,7 s | 25,1–26,1 | ~203 Mio |
| **`-ub 1024`, KV q4_0** | **16,9–17,2 s** | **25,3–26,0** | **440–607 Mio** |
| `-lm none` (experts verrouillés) + `-ub 1024` | 19,7 s | 25,7 | 137 Mio ; écarté (8 Go de RAM bloqués pour ~1 s) |

À **32 K jetons réels**, `-ub 1024` + KV q4_0 préremplit en **74,8 s** contre 82,3 s avec KV q8_0 (et 155,8 s dans la campagne de Codex avec `-ub 256`). La génération est identique (20,9 contre 20,7 jetons/s) et le code est retrouvé avec une réponse quasi identique mot pour mot. Résultats : `results/prefill-tri-20261206T182402Z`, `prefill-confirm-20261206T183426Z`, `kv-long-20261206T203418Z`.

**Réglage retenu pour le chat :** `-ub 1024 -ctk q4_0 -ctv q4_0`, tout le reste inchangé. **Activé** le 6 décembre à 22 h dans `Start-Qwen.ps1` (sauvegarde `Start-Qwen.ps1.avant-20261206`) ; contrôle sur 8081 en IQ2_XXS : 25,6 jetons/s en court (`results/20261206T210414Z-xxlctyup.json`).

## Phase 2 — qualité des quants (mesuré)

**Divergence KL face à Q8_0** (corpus figé `results/qualite-corpus`, 16 × 2 048 jetons, ~16 K jetons notés ; `results/qualite-kld/`) :

| Quant | Fichier principal | KLD moyenne | KLD médiane | KLD 99ᵉ c. | Même top-1 |
|---|---:|---:|---:|---:|---:|
| UD‑IQ2_XXS (actuel) | 11,9 Go | 0,324 | 0,061 | 3,53 | 80,4 % |
| GSQ‑RCO Q2_K_XL | 14,5 Go | 0,324 | 0,042 | 3,92 | 81,7 % |
| GSQ‑RCO IQ3_XXS | 15,5 Go | 0,251 | 0,033 | 3,15 | 83,5 % |
| UD‑IQ3_XXS | 17,2 Go | **0,159** | **0,021** | **1,97** | **86,4 %** |

Incertitude sur le top-1 : environ ±0,3 point.

**Vitesse et mémoire** (`-ub 1024`, KV q4_0 ; 37 couches d'experts CPU pour les 3 bits ; `results/vitesse-quants-20261206T192451Z`) :

| Quant | Court | 8 K génération | 8 K préremplissage | RAM libre min. | VRAM libre |
|---|---:|---:|---:|---:|---:|
| UD‑IQ2_XXS | 26,7–26,8 | 24,9–25,6 | 17,1 s | 6,3 Go | 440–607 Mio |
| GSQ‑RCO IQ3_XXS | 21,2 | 21,3–21,9 | 19,9 s | 3,5 Go | 385–553 Mio |
| UD‑IQ3_XXS | 21,8–22,1 | 21,0–21,4 | 20,7–21,3 s | **1,3 Go** | **97 Mio** |

**51 tâches vérifiables** (`scripts/taches.py`, budget de raisonnement 2 048, une exécution) :

| Quant | Score | Médiane par tâche | Échecs |
|---|---:|---:|---|
| UD‑IQ2_XXS | 51/51 | 14,0 s | aucun |
| GSQ‑RCO IQ3_XXS | 50/51 | 19,8 s | `stock` |
| UD‑IQ3_XXS | 49/51 | 21,0 s | `py-defaut`, `c-iso` |

## Lecture

- **Le banc de tâches est saturé.** Les trois quants font 49–51/51, et un écart de 1 ou 2 tâches est du bruit. Il montre seulement que l'IQ2_XXS reste bon sur ce niveau d'exercices ; il ne départage pas les quants. Pour trancher, il faut un banc plus difficile.
- **La divergence KL est le seul signal discriminant**, et il va nettement en faveur du 3 bits Unsloth : écart moyen divisé par deux, pires cas presque divisés par deux.
- **L'Unsloth IQ3_XXS est trop juste en mémoire pour l'usage quotidien** : 1,3 Go de RAM libre et moins de 100 Mio de VRAM, alors que toutes les applis étaient fermées. Si l'on passe au 3 bits sur ce PC, le GSQ‑RCO IQ3_XXS est l'option réaliste. L'Unsloth deviendrait viable avec 40 Go de RAM.
- **Coût du 3 bits :** environ −18 % en génération (21–22 au lieu de 26 jetons/s), qui reste dans la fourchette visée de 20–30.

## Phase 2 bis — banc difficile (mesuré)

`scripts/taches_difficiles.py` : 33 tâches (17 problèmes type olympiades, 3 énigmes à solution unique vérifiée, 3 sorties Python piégeuses, 10 fonctions à spécification exigeante avec 4 à 16 tests). Réponses calculées par force brute ; le correcteur accepte les 10 implémentations de référence. Budget de raisonnement 4 096, glouton, une exécution, `-ub 1024`, KV q4_0.

| Quant | Score | Échecs | Jetons générés (total) | Temps total | Budget atteint |
|---|---:|---|---:|---:|---:|
| UD‑IQ2_XXS | 30/33 | `m-egyptien`, `c-csv`, `c-lis` | 59 401 | 2 111 s | 4 tâches |
| GSQ‑RCO IQ3_XXS | 31/33 | `c-csv`, `c-lis` | 44 792 | 2 001 s | 2 tâches |

Résultats : `results/difficiles-iq2xxs-20261206T210831Z`, `results/difficiles-gsq3xxs-20261206T214352Z`.

- Le banc reste presque saturé : 30 contre 31 est du bruit. Le modèle est très fort sur ce type d'exercices, même en 2 bits.
- Le 3 bits a généré 25 % de jetons en moins au total. Ce n'est pas systématique (moins de jetons sur 18 tâches sur 33) : l'écart vient surtout de quelques tâches longues où l'IQ2 tourne en rond jusqu'au budget. Résultat pratique : le **temps de réponse est le même** (médiane 48,6 s contre 49,0 s) malgré 22 contre 28 jetons/s.

## Décision (6 décembre, 22 h)

**Quant retenu : GSQ‑RCO IQ3_XXS**, par la règle 1 du plan : c'est le plus précis qui tient ≥ 20 jetons/s en court et ≥ 15 à 8 K, sans relecture disque massive (défauts de page du même ordre que l'IQ2_XXS).
- Précision : KLD moyenne 0,251 contre 0,324, top‑1 83,5 % contre 80,4 % (±0,3) — l'écart est net.
- Tâches : indécis sur 84 tâches ; temps de réponse équivalent sur les problèmes difficiles.
- Coûts acceptés : 20,6–21,9 jetons/s au lieu de 25–27 ; RAM libre minimale 3,5 Go au lieu de 6,3 Go, mesurée applis fermées.
- Activé sur 8081 (`-ncmoe 37`, sinon même profil) : 20,6 jetons/s en court (`results/20261206T221934Z-9m6imli9.json`), VRAM 5 394/6 144 Mio utilisés.
- Retour arrière : `Start-Qwen.ps1 -Model 35B -Quant IQ2` relance l'ancien profil. À utiliser si la RAM manque avec beaucoup d'applis ouvertes (signe : génération qui chute nettement sous 20 jetons/s).

## Phase 3a — où passe le temps d'un jeton (mesuré, 6 décembre, 23 h)

**Instrument.** J'ai ajouté au backend CPU instrumenté (`GGML_MOE_PROFILE`, compilé par `llama-src/build-profile-cpu.cmd`) un chronométrage du thread 0 par nœud du graphe, du début du nœud à la barrière qui le suit. Il est cumulé par opération et, pour `MUL_MAT_ID`, par format des poids, avec l'horloge. On en tire la part réelle de chaque jeton. Script : `scripts/profiler_part_experts.py`. Patch : `patches/instrumentation-cpu-et-microbanc.patch`.

**Profil GSQ‑RCO IQ3_XXS du chat, génération de 1 024 jetons** (`results/part-experts-gsq3xxs-20261206T222745Z`) :

| Poste | ms par jeton | Part |
|---|---:|---:|
| Jeton complet (21,2 jetons/s) | 47,3 | 100 % |
| Graphes CPU (38 par jeton, un par couche) | 17,7 | 37 % |
| dont experts CPU (`MUL_MAT_ID`) | 16,2 | 34 % |
| — IQ3_S | 7,4 | |
| — **IQ1_M (une seule couche, la n° 1)** | **3,8** | |
| — IQ2_S / IQ2_XXS / IQ2_XS / IQ3_XXS | 2,0 / 1,2 / 1,1 / 0,6 | |
| Reste : GPU, transferts, synchronisations | ≈ 30 | ≈ 63 % |

**Micro-banc isolé** (`test-backend-ops perf`, formes exactes de Qwen4 : 256 experts, 8 actifs, un jeton, 12 threads) :

| Format | gate/up 2 048 → 512 | down 512 → 2 048 |
|---|---:|---:|
| IQ1_M | 370 µs | 275 µs |
| IQ2_XXS | 247 µs | 207 µs |
| IQ2_XS | 270 µs | 227 µs |
| IQ2_S | 288 µs | 210 µs |
| IQ3_XXS | 306 µs | 242 µs |
| **IQ3_S** | **457 µs** | **361 µs** |
| Q2_K (réorganisé) | 91 µs | 93 µs |
| Q4_K (réorganisé) | 99 µs | 107 µs |

- Pour tous les formats sauf un, le temps mesuré dans le serveur correspond à 30–46 % de la prédiction « tous les experts au CPU ». C'est cohérent avec le cache GPU de 1 024 Mio, qui sert le reste.
- **Exception : la couche 1 (IQ1_M).** Elle coûte 3,8 ms dans le serveur, alors que son pire cas isolé est de 0,74 ms. La cause n'est pas le noyau ; je ne l'ai pas encore trouvée (groupe de cache à une seule couche ?).
- Les formats IQ sont **4 à 5 fois plus lents** au CPU que les K-quants réorganisés. C'est la marge d'un noyau IQ3_S dédié.

**Gain immédiat : experts de la couche 1 sur la RTX** (`-ot 'blk\.(0|[2-9]|[12][0-9]|3[0-6])\.ffn_(gate|up|down)_exps=CPU'` au lieu de `-ncmoe 37`). A/B alterné T‑C1‑C1‑T, binaires de production (`results/couche1-gpu-20261206T223731Z`) :

| | Court | 8 K génération | 8 K préremplissage | VRAM libre min. |
|---|---:|---:|---:|---:|
| Témoin `-ncmoe 37` | 20,9 / 21,8 | 21,6 / 22,0 | 19,7 s | 541 Mio |
| Couche 1 sur la RTX | **24,0 / 24,1** | **23,3 / 23,3** | 19,5 s | 338 Mio |

Soit +12,6 % en court et +6,9 % à 8 K, avec rappel correct. **Activé sur 8081** à 22 h 45 : 22,7 jetons/s au premier contrôle (`results/20261206T224515Z-hs6i_kvi.json`).

**Après ce gain** (`results/part-experts-gsq3xxs-l1gpu-20261206T223619Z`), les experts CPU pèsent **11,4 ms sur 41,8 ms par jeton, soit 27 %**.

## Phase 3b — trace GPU du profil actuel (mesuré, nuit du 6 au 7 décembre)

Trace Nsight sur le profil du chat (GSQ‑RCO IQ3_XXS, couche 1 sur la RTX), 127 pas de décodage (`results/trace-gpu-20261206T224843Z`, scripts `scripts/profiler_gpu.py` et `scripts/analyser_trace.py`). La capture ralentit le décodage : 19,4 jetons/s pendant la trace, 23,7 juste après. Les durées ci-dessous sont celles de la trace.

| Par pas de 51,5 ms | ms |
|---|---:|
| Noyaux GPU (union) | 24,3 |
| dont `mul_mat_vec_q` | 16,4 |
| Copies seules | 1,9 |
| **GPU sans activité** | **25,3** |
| … pendant que l'hôte est dans `cudaGraphLaunch` | 10,8 |
| … pendant le calcul CPU (aucun appel CUDA) | 7,1 |
| … pendant des copies / synchronisations | 3,8 / 3,5 |

- 2 579 noyaux et **73 lancements de graphes CUDA** par jeton. Un lancement dure 60 µs plus environ 3,6 µs par nœud (médiane 145 µs). Le premier noyau démarre **à la fin** de l'appel.
- Enchaînement d'une couche : routeur → copie de l'activation vers le CPU → le GPU calcule les experts présents dans son cache **pendant** que le CPU calcule les autres (ce recouvrement existe déjà) → résultat CPU renvoyé → **copie 34 µs + synchronisation 21 µs + `cudaGraphLaunch` 160 µs** → le GPU repart. Ce délai d'hôte de ~215 µs par couche est sur le chemin critique.
- `mul_mat_vec_q` par format : le noyau CUDA IQ3_S tourne à 34–70 Go/s seulement (gate/up 51 µs, down 106 µs pour 8 experts). Le lm_head en Q6_K atteint ~200 Go/s (2,1 ms par jeton).
- `quantize_q8_1` est lancé 437 fois par jeton, une fois par produit, y compris pour des entrées identiques. La fusion gate+up+GLU des experts ne s'applique pas sur ce graphe (deux produits et une GLU séparés), pour une raison non élucidée.

**Essais de réglages (A/B alternés, binaires de production)** :
- CUDA graphs désactivés (`GGML_CUDA_DISABLE_GRAPHS=1`) : **14,7 jetons/s contre 23,7**. Lancer les noyaux un par un coûte environ 10 µs chacun sur ce PC (WDDM). Écarté (`results/graphes-cuda-20261206T225350Z`).
- Graphes découpés en morceaux de 16/32/64 nœuds (`GGML_CUDA_GRAPH_CHUNK_SIZE`) : 24,0–24,5 contre 24,05–24,26, aucun effet. Écarté (`results/chunk-graphes-20261206T230217Z`).

**Chantier engagé : pré-lancement du graphe GPU pendant le calcul CPU** (branche `phase3b` de `llama-baseline`, activé par `GGML_SCHED_PRELAUNCH=1`). Pendant que le fil principal calcule les experts CPU d'une couche, un fil auxiliaire met en file sur le flux CUDA trois choses : un noyau qui attend un drapeau en mémoire épinglée, les copies des résultats CPU, puis le graphe suivant. Le fil principal lève le drapeau dès la fin du calcul CPU. Gain visé : les ~215 µs par couche, soit jusqu'à ~7 ms par jeton (estimation, à mesurer).

### Résultats du pré-lancement et de la fusion (mesuré, nuit du 7 décembre)

**Pré-lancement** (`patches/phase3b-prelancement.patch`) :
- Il s'engage environ 34 fois par jeton.
- Sa sortie greedy est identique au caractère près.
- Sur un build local MSVC/CUDA 13, il gagne +3 % en court et +5 % en 8K (`results/prelaunch-20261206T234125Z`, `results/prelaunch-8k-20261206T234756Z`). Mais ce build est lui-même ~5 % plus lent que la release officielle, qui embarque des DLL CPU compilées avec clang + OpenMP. Prélancement compris, il ne fait qu'égaler la production.
- Une fois le patch injecté dans le runtime de production (DLL CPU officielles, `downloads/mix-b`, `mix-d`), l'écart tombe dans le bruit : production 22,8 / 24,2 j/s en court et 23,5 / 23,6 en 8K, contre 24,6 / 24,1 et 23,7 / 23,2 avec fusion + prélancement (`results/fusion-prelaunch-20261207T002107Z`). **Non activé.**

**Fusion gate+up+GLU des experts du cache MoE** (`patches/fusion-glu-cache-moe.patch`) :
- **Cause élucidée** : les experts du cache sont des vues (`ggml_view_3d`) d'une banque mémoire. La vue de `up` s'insérait dans le graphe entre les produits `gate` et `up`, alors que la fusion CUDA exige trois nœuds consécutifs.
- Le correctif ajoute ces vues au graphe en amont. La trace confirme que la fusion s'applique : 2 579 → 2 441 noyaux par jeton.
- Le temps de noyaux GPU ne bouge presque pas (24,3 → 24,0 ms), et le débit non plus.

**Conclusion** : le GPU est inactif plus de la moitié du pas. Le chemin critique, c'est le calcul CPU des experts et les synchronisations, pas les noyaux ni les lancements GPU. Les optimisations côté GPU plafonnent sur cette machine. Côté CPU, le noyau AVX2 IQ3_S est déjà optimisé à la main ; le seul gros levier, un repack en Q4_K, demanderait ~3,3 Go de RAM, hors budget.

**Piste suivante, prédiction MTP** : le GGUF GSQ‑RCO contient la couche MTP (blk.40). Ses experts sont placés au CPU par `-ot`. Test de fumée, 2e requête : production 25,3 j/s, MTP à 1 jeton **28,3** (97/102 acceptés), MTP à 2 jetons 26,7 (121/155). A/B complet en cours.

### Prédiction MTP retestée (mesuré, A/B alternés, binaires de production)

- **Piège de mesure corrigé.** Dans `banc.py`, un `-ot` ajouté par une variante remplace celui de `%PROD`. Le premier essai (`results/mtp-20261207T003834Z`, 4,8 j/s) avait ainsi tous les experts sur la RTX. Il faut écrire une seule regex qui inclut la couche 40.
- **MTP à 1 jeton, réglages par défaut** (`results/mtp-20261207T013524Z`) : décodage +6 % (24,8 contre 23,6 j/s en court, 24,7 contre 23,1 en 8K), mais **prefill 8K de 41,7 s contre 19,4**.
- **Cause du prefill lent** : un débordement de VRAM. La trace de prefill (`results/trace-gpu-prefill-mtp-20261207T015150Z` et `-prefill-20261207T015320Z`) montre les mêmes 570 décompressions IQ1_M qu'en temps normal (couche 1, MMQ ne gère pas IQ1_M), mais 13,9 ms chacune au lieu de 0,02 ms, et des GEMM cuBLAS 20× plus lentes. Le contexte de brouillon ajoute ~540 Mio (K/V f16 de 180 Mio, tampon de calcul de 358 Mio, surtout des logits). La VRAM libre tombe de 344–513 à 40–140 Mio, et WDDM pagine.
- **MTP en mémoire réduite** (`-ctkd q4_0 -ctvd q4_0 --spec-draft-n-ubatch 64`, `results/mtp-vram2-20261207T021011Z`) : court 24,8 contre 23,8 (+4 %), décodage 8K 23,3 contre 23,2 (=), prefill 8K 25,0 s contre 19,6. L'acceptation est de 81–93 %, avec 1,85 jeton en moyenne par pas. Sur cette machine, vérifier 2 jetons double presque le travail des experts au CPU, qui est le goulot. **Non activé.**

### Bilan de la phase 3 (nuit du 6 au 7 décembre)

| Chantier | Résultat mesuré | Décision |
|---|---|---|
| Couche 1 (IQ1_M) sur la RTX | +12,6 % court, +6,9 % 8K | **Activé** |
| CUDA graphs off / découpés | −38 % / aucun effet | Écarté |
| Pré-lancement du graphe GPU | ≈ 0 sur le runtime de production | Écarté (patch conservé) |
| Fusion gate+up+GLU (cache MoE) | s'applique (−138 noyaux/jeton), débit ≈ 0 | Écarté (patch conservé) |
| MTP | +4 % court, 0 en 8K, prefill +28 % | Écarté |

Le décodage est limité par le calcul CPU des experts IQ3_S (~16 ms par jeton) et par les synchronisations CPU↔GPU sous WDDM. Les leviers restants sortent du réglage logiciel courant :
- HAGS (planification GPU matérielle de Windows) : **déjà actif** sur la RTX 2060 (dxdiag : `DriverSupportState:Stable Enabled:True`), rien à gagner de ce côté ;
- un noyau CPU IQ3_S réorganisé (gros chantier) ;
- un démarrage Linux pour s'affranchir de WDDM.

## Matinée du 7 décembre — idées des signets X (plan `PLAN-20261207.md`)

### Étape 1 : grand cache MoE à la place des couches fixes (mesuré, A/B alternés, binaires de production)

La RAM était chargée ce matin par les applications ouvertes (minimum 0,7 à 1,2 Go libre, environ 220 000 pages lues par passage). Les écarts entre passages alternés restent comparables, mais avec plus de bruit.

| Variante (`results/grand-cache-20261207T084510Z`, `grand-cache-l1-20261207T085746Z`) | court | décodage 8K | prefill 8K | VRAM libre min. |
|---|---|---|---|---|
| Production (couches 1 et 37–39 sur la RTX, cache 1 024) | 22,2–24,1 | 23,1–23,6 | 19,7–23,7 s | 336 Mio |
| Tous les experts au CPU (`-cmoe`), cache 1 792, part 0,95 | 22,0 / 22,1 (−7 %) | 21,9 (−6 %) | 24,1 s | 694 Mio |
| Idem, part 0,99 | 19,6 / 19,5 (−17 %) | 20,6 / 20,9 | 23,8 s | 694 Mio |
| **Couche 1 sur la RTX, couches 0 et 2–39 au CPU, cache 2 048, part 0,95** | **23,8 / 24,2 / 24,2 (+5,2 %)** | **24,8 / 24,8 / 24,8 (+6,1 %)** | 24,0 s (+1,7 %) | 436 Mio |

- `-cmoe` seul perd parce que la couche 1 (IQ1_M) repasse au CPU, où elle est lente.
- La part 0,99, qui était la meilleure sur la 1660 Super en PCIe x4, est nettement moins bonne ici. Le lien de la G14 est plus large, et les envois vers le cache paient.
- Le gagnant bat la production dans chaque paire alternée. **Activé sur 8081** (`Start-Qwen.ps1`, profil GSQ3) ; `banc.py` (`%PROD`), `profiler_gpu.py` et `banc_ngram.py` suivent le nouveau profil.

## Matinée du 7 décembre — Étape 3 : spéculation n-gram (`--spec-type ngram-mod`)

A/B alterné P N N P (`scripts/banc_ngram.py`, greedy, 1 400 jetons max, profil de production de l'étape 1), `results/ngram-20261207T091019Z`.

| Tâche | Témoin P (j/s) | n-gram N (j/s) | Brouillons acceptés |
|---|---|---|---|
| Réécriture de code (90 lignes recopiées) | 24,65 / 24,58 | 38,39 / 38,33 | 662 / 704 |
| Prose (cache LRU/LFU) | 26,11 / 26,15 | 26,64 / 26,34 | aucun brouillon |

- **Mesuré.** +56 % sur la réécriture, et le texte produit est identique à celui du témoin. En prose, aucun brouillon n'est proposé et le débit ne baisse pas.
- **Observé.** En prose, le texte de N s'écarte de P à partir du 68ᵉ caractère, mais reste cohérent et traite le même sujet. Le non-déterminisme du calcul en virgule flottante et du cache MoE suffit à l'expliquer, mais il n'a pas été isolé.
- Le modèle n'a pas renommé `main` en `lancer`, ni avec ni sans n-gram. C'est un comportement du modèle, pas un effet de la spéculation.
- **Activé** sur 8081 le 7 déc. : `'--spec-type', 'ngram-mod'` dans `Start-Qwen.ps1`, `/health` OK.

## Matinée du 7 décembre — Étape 2 : taux de succès du cache MoE

`scripts/taux_cache.ps1` lance `llama-completion -v`, qui se ferme proprement : les compteurs du cache ne s'écrivent qu'à la fermeture, et les bancs, qui tuent le serveur, ne les ont jamais eus. Le prompt est la prose LRU/LFU, en greedy, sur 800 jetons au plus (`results/taux-cache-20261207T102117`).

| Profil | Couches lues dans le cache | Taux de succès au décodage | Experts calculés au CPU par jeton | Part des experts servis par la RTX* |
|---|---|---|---|---|
| Ancien : couches 1 et 37–39 fixes sur la RTX, cache de 1 024 Mio | 36 | 57,2 % | ≈ 114 (799 jetons) | ≈ 61 % |
| Nouveau : couche 1 sur la RTX, cache de 2 048 Mio | 39 | 72,3 % | ≈ 73 (247 jetons) | ≈ 73 % |

\* Estimé : (couches fixes sur la RTX + couches du cache × taux de succès) / 40.

- **Lecture.** Le grand cache retire environ un tiers des calculs d'experts au CPU, mais le débit ne gagne que 5–6 %. Le reste du temps par jeton n'est donc pas proportionnel au travail CPU des experts : synchronisations CPU↔GPU, attention et parties denses comptent aussi. C'est cohérent avec le profilage du 6 décembre.
- **Réserve.** Les deux réponses n'ont pas la même longueur : le nouveau profil s'est arrêté seul à 247 jetons. Un passage court donne plus de poids au cache froid du début, ce qui défavorise plutôt le nouveau profil. Les ordres de grandeur restent donc valables.
- Au préremplissage (micro-lots > 8), le taux de succès reste d'environ 10 % dans les deux profils : le cache sert le décodage, pas le préremplissage.
