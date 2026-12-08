# Reprise du projet Qwen4‑35B sur RTX 2060 Max‑Q

**État vérifié le 6 décembre 2026.** Ce document est le point d'entrée pour reprendre le projet dans un autre harness d'IA. Les rapports datés à la racine décrivent les étapes antérieures ; leurs mentions de « réglage actuel » désignent la date de leur rédaction. Les chiffres ci-dessous distinguent la fenêtre **configurée** du nombre de jetons **réellement évalués**.

## État immédiat

Le chat principal utilise le binaire précompilé `llama.cpp` **b12987**, commit `ef708d40d279b64536dc80cbdcd039ae28bbafda`, sur `127.0.0.1:8081`. Son lanceur est `C:\Users\andre\Documents\Codex\2026-12-04\https-github-com-nbald-llama-cpp\Start-Qwen.ps1`. Paramètres actifs : Qwen4‑35B‑A3B `UD-IQ2_XXS`, CUDA, `-ngl 99`, `-ncmoe 36`, cache MoE GPU de 1 024 Mio, `--moe-cache-cpu-share 0.95`, 12 threads, K/V `q8_0`, Flash Attention, micro-lots de 256, un slot et **73 728 jetons configurés**. Le serveur 4B existe aussi sur le port 8080. Le port d'essai 8091 n'a pas de serveur permanent.

Le profil actif donne **26,13 jetons/s** sur deux prompts courts ; à **8 192 jetons réellement évalués**, il retrouve le code placé au début, préremplit en **38,00 s** et génère 512 jetons à **26,55 jetons/s**. Ces deux mesures sont dans [le contrôle du chat](results/20261206T014849Z-82tg3j_y.json) et [le contrôle 8 K](results/chat-optimise-8192.json). Le débit varie avec la charge CPU, la température et la disponibilité de la VRAM : ne pas considérer une seule exécution comme un gain.

**Travail en attente :** la fusion GPU `scale → SiLU` a été compilée et comparée au témoin. Les sorties sont identiques, mais la trace montre que le nouveau noyau ne s'exécute jamais. Le patch reste expérimental et ne doit pas être activé sur le chat. La prochaine piste prioritaire est le calcul des experts CPU.

## Machine et fichiers

| Élément | État |
|---|---|
| GPU | RTX 2060 Max‑Q 6 Gio, Turing `sm_75`, pilote NVIDIA 616.64, Windows WDDM |
| CPU / RAM | Ryzen 9 4900HS, 8 cœurs / 16 threads, 24 Gio de RAM |
| Moteur actif | Distribution Windows CUDA 12.4 de `llama.cpp` b12987 dans le dossier du lanceur ci-dessus |
| Moteur expérimental | Source du même commit dans [llama-src](llama-src/) ; témoin propre dans [llama-baseline](llama-baseline/) |
| Compilateur local | Visual Studio Build Tools 2022, MSVC 19.44 ; toolkit CUDA 13.0 local dans `downloads/cuda-13/` |
| Qwen4 principal | Deux GGUF dans `C:\Users\andre\Documents\Codex\2026-12-04\https-github-com-nbald-llama-cpp\models\UD-IQ2_XXS\` : environ 23,4 Go ensemble, dont la table PLE lue à la demande |
| Autres modèles | Qwen3.6‑35B‑A3B IQ3_S dans [models](models/) ; Qwen3.5‑4B Q4_K_M dans le dossier du lanceur |

Le modèle Qwen4 **n'est pas dupliqué** dans ce projet : les scripts de test pointent vers son emplacement dans le dossier du lanceur. Le dossier `downloads/` contient les outils de profilage, le toolkit CUDA local et les binaires A/B, soit plusieurs Gio utiles à une reprise. `results/` garde les mesures brutes. Les premiers 63 fichiers ont été copiés dans [results/initial-20261204](results/initial-20261204/) pour rendre le rapport initial consultable depuis ce projet.

## Ce qui a été fait et ce qui a tenu

1. **Point de départ et contexte.** Le premier profil CUDA tenait environ **20 jetons/s** avec 73 728 jetons configurés. Un contexte configuré à 147 456 avait retrouvé un code dans une entrée de 9 133 jetons, mais le débit avait fortement baissé. Le palier 73 728 a été retenu comme le plus grand testé à au moins 95 % du meilleur débit de la série initiale. Voir [rapport initial](RAPPORT-QWEN4-RTX2060.md) et ses fichiers bruts copiés.
2. **Placement et cache MoE.** Un A/B alterné sur deux prompts fixes a comparé le placement automatique au placement de 36 couches d'experts côté CPU, avec 1 024 Mio de cache GPU et part CPU 0,95. La médiane est passée de **20,06 à 25,41 jetons/s**, soit **+26,7 %**, pour 73 728 jetons configurés. La marge VRAM est passée d'environ **835 à 255 Mio**. Le cache et la part CPU limitent les transferts PCIe ; le gain est un effet de **configuration du moteur**, pas d'une modification des poids. Voir [campagne A/B](CAMPAGNE-RTX2060.md) et [résultats bruts](results/campagne-20261205T002417Z/).
3. **Charge longue réelle.** Avec ce profil antérieur à 8 threads, les entrées réellement évaluées de 8 192, 20 480, 32 768 et 65 536 jetons donnaient respectivement **25,45, 23,19, 19,91 et 17,04 jetons/s** en génération. À 65 536, le préremplissage prenait **338,33 s**. La capacité configurée de 73 728 n'implique donc pas 26 jetons/s quand elle est remplie. Le test vérifie le rappel d'un code placé au début, pas un raisonnement complet sur document.
4. **Threads et part CPU.** À placement/cache fixes, 12 threads ont légèrement devancé 8 threads dans des passages alternés : médianes **25,90 contre 25,18 jetons/s** sur les prompts courts. Le contrôle à 512 jetons a donné **27,35** à 12 threads contre **26,43 et 26,81** aux témoins qui l'encadraient. Les parts de cache CPU 0,93 et 0,95 étaient quasiment égales à 512 jetons ; le chat conserve 0,95, validé aussi sur le préfixe long. Voir [profilage et validations](PROFILAGE-CPU-GPU.md).
5. **Profilage CPU/GPU.** Nsight a enregistré environ **2 631 noyaux GPU**, 220 copies et 510 appels CUDA par jeton dans une capture ralentie par le profilage. `mul_mat_vec_q` y totalise 17,06 ms de temps de noyau cumulé par pas. Very Sleepy a montré environ **5,92 cœurs** occupés sur ses piles OpenMP/GGML, sans symboles suffisants pour isoler les experts. Les [compteurs CPU ajoutés au moteur](llama-src/ggml/src/ggml-cpu/ggml-cpu.c) ont ensuite séparé les étapes de `mul_mat_id` : sur la fenêtre mesurée, le calcul des experts représente **93,6 % des cinq étapes instrumentées**, la barrière de routage **4,9 %**. Ce sont des temps additionnés sur les threads, pas une part du temps de réponse. Voir [trace GPU](results/profil-20261205T164724Z/decode.nsys-rep), [capture CPU](results/cpu-20261206T012709Z/decode.sleepy) et [journal instrumenté](results/experts-20261206T110628Z/server.log).
6. **Marge VRAM.** À 512 jetons par prompt, `-ncmoe 38 --moe-cache-mib 768` donne **25,25 jetons/s** et environ **950 Mio libres**, contre **25,65 puis 26,85 jetons/s** et 127–167 Mio pour les témoins `36/1024`. À 8 192 jetons réels, le profil 38/768 donne **24,21 jetons/s** après 40,62 s de préremplissage, contre **26,55** après 38,00 s pour le chat actif. Le code est rappelé et le préfixe réutilisé. Ce compromis a été **écarté comme défaut** pour préserver le débit ; il reste un profil de secours si la marge VRAM devient prioritaire. Voir [rapport de placement](OPTIMISATIONS-20261206.md) et [mesure longue](results/placement-long-20261206T111042Z/result.json).

Les autres voies testées au départ n'ont pas battu CUDA standard sur le 35B : à 4 096 jetons configurés, **CUDA 20,36**, prédiction MTP intégrée **16,66**, et Vulkan **15,28 jetons/s** sur les deux prompts courts. Le CPU seul avait livré **8,44 jetons/s** sur un `tg128` initial. Les essais de cache de 256/512 Mio, les parts CPU inférieures et le placement automatique sont détaillés dans [la campagne](CAMPAGNE-RTX2060.md). Ces chiffres viennent de protocoles différents ; ils servent à orienter les essais, pas à calculer un pourcentage global unique.

## Modèles et autres moteurs envisagés

| Option sur cette machine | Résultat observé | Décision actuelle |
|---|---|---|
| Qwen4‑35B‑A3B IQ2_XXS | 26,13 jetons/s courts sur le chat ; 26,55 à 8 K réels ; raisonnement 5/6 sur six exercices avec budget 2 048, médiane 24,3 s | Profil principal pour raisonnement interactif |
| Qwen3.5‑4B Q4_K_M | 57,10 jetons/s courts à chaud ; 47,21 à 8 K ; 34,95 à 32 K ; 5/6 sur les mêmes exercices à budget 2 048 mais médiane 37,3 s | Solution rapide pour extraction ou tâches courtes ; sa justesse dépend beaucoup du budget de réflexion |
| Qwen3.6‑35B‑A3B IQ3_S | 24,25 jetons/s courts dans le meilleur profil mesuré ; 25,44 à 8 K après 60,26 s de préremplissage ; 5/6 à budget 2 048, médiane 94,0 s | Aucun gain de vitesse décisif face à Qwen4 sur ce PC |
| Strata / Inkling 2 Mini | Pas de mesure locale comparable sur ce matériel | Hypothèses à tester seulement après le travail actuel ; ne pas leur attribuer un gain local |

Les six exercices de justesse sont un **petit contrôle ciblé**, une exécution par condition, pas un benchmark général. Les modèles n'ont pas la même quantification. Le comparatif détaillé et ses limites sont dans [COMPARAISON-MODELES.md](COMPARAISON-MODELES.md). Le chiffre externe d'environ 50 jetons/s publié pour Qwen3.6 provient d'une 2060 SUPER 8 Go et d'un Ryzen 9600X avec AVX‑512, donc ne prédit pas ce portable.

## Fusion GPU : état exact de l'expérience

La trace détaille **7 697 occurrences de `scale_f32 → SiLU` sur 95 pas de décodage**, soit environ 81 par jeton sur le même flux. Le [patch GPU isolé](patches/gpu-fusion.patch) ajoute un noyau `scale_silu_f32` et une garde de graphe limitée aux tenseurs F32 contigus. La source expérimentale dans [llama-src](llama-src/) contient aussi l'instrumentation CPU conditionnelle ; elle n'est pas activée sans `GGML_MOE_PROFILE`.

Avec MSVC 2022 et CUDA 13.0 pour `sm_75`, le témoin et la variante ont **compilé avec succès**. Leurs exécutables sont dans `downloads/ab-temoin/llama-cuda/` et `downloads/ab-fusion/llama-cuda/`. Après avoir restauré `ggml-base.dll` du témoin dans la variante, la comparaison SHA‑256 de tous les fichiers montre que **seule `ggml-cuda.dll` diffère** :

| Binaire | SHA‑256 de `ggml-cuda.dll` |
|---|---|
| Témoin | `5edea2678c9b9907e95dfbbbf11e1cd019296d951c7124a5e8b9ea00a12ed844` |
| Fusion | `244c0e75aded8d8e484754f2b7ee80baed3a627dc645faec3fcc010f537de51e` |

**Aucun gain GPU n'est établi.** [scripts/comparer_fusion.py](scripts/comparer_fusion.py) a exécuté un A/B/B/A sur deux prompts de 512 jetons. Témoin : **26,14 puis 26,88 jetons/s** ; variante : **27,22 puis 27,05 jetons/s**. Les sorties gloutonnes sont identiques. Résultats : [A/B GPU](results/fusion-ab-20261206T161528Z/). La [trace de la variante](results/fusion-trace-fusion-20261206T161952Z/decode.nsys-rep) montre environ **2 601 noyaux par pas**, mais **zéro `scale_silu_f32`** : le nouveau noyau n'a pas été pris par le graphe. Le petit écart de débit relève vraisemblablement de la variabilité. [scripts/executer_fusion_ab.py](scripts/executer_fusion_ab.py) n'a jamais été exécuté ni validé.

`llama-baseline/` est revenu à une source Git propre au commit témoin. Son `build-cuda-vs2022/bin/ggml-cuda.dll` a été remis au binaire témoin. La trace d'incrémentalité Ninja de ce build a été perdue lors d'une inspection : une prochaine reconstruction peut recompiler beaucoup de fichiers. Les deux ensembles `downloads/ab-*` restent les artefacts fiables pour le premier A/B. Ne pas les remplacer par une compilation ou un téléchargement sans archiver les résultats.

## Reprise recommandée, dans l'ordre

1. Vérifier l'état réel des ports 8080 et 8081 et la VRAM avant de lancer de nouveaux essais ; le chat 35B sur 8081 était arrêté pendant l'A/B, tandis que le 4B sur 8080 était en veille.
2. **Priorité : experts CPU.** Profiler le temps des blocs ou comparer un seul changement de noyau/chunking à un témoin compilé identiquement. Ne pas déduire d'un temps CPU additionné un gain possible sur le chemin critique sans A/B.
3. Si la fusion GPU est reprise, instrumenter les rejets de `ggml_cuda_can_fuse` sur le graphe Qwen4. La branche `build_hc_mix` avec injection intercale une vue entre `scale` et `SiLU` ; l'adjacence des noyaux CUDA ne prouve pas celle des nœuds GGML. Vérifier le lancement du noyau fusionné dans une trace avant de refaire l'A/B, puis contrôler la sortie, le débit et un contexte réel de 8 K. Ne l'activer sur 8081 qu'après gain confirmé.
5. Ensuite seulement, décider entre plus de marge VRAM, un modèle plus petit, ou un autre moteur. Mesurer chaque option sur ce portable avec les mêmes entrées et un contexte réellement rempli.

Le lanceur du chat actif n'a pas été modifié dans cette phase. Les expérimentations sont réversibles ; les fichiers bruts et les commandes exécutées sont conservés. [Index du dossier](README.md) · [scripts](scripts/README.md) · [résultats](results/INDEX.md).
