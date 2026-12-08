# Qwen4‑35B sur RTX 2060 Max‑Q

*Dossier de départ pour un projet Codex · 5 décembre 2026*

## Objectif du projet

Accélérer la **génération interactive** de Qwen4‑35B sur ce PC, puis agrandir autant que possible la fenêtre de contexte à débit comparable. Le point de départ est **20,0 jetons/s à 73 728 jetons de contexte configurés**. Une cible de **24 jetons/s** représente un gain de 20 %. Elle reste à mesurer localement avec le même GGUF et les mêmes entrées.

Le projet doit aussi étudier une **interface d’exécution bare metal adaptée à cette machine**. La première version proposée est un backend d’inférence spécialisé à bas niveau, capable de gérer explicitement les transferts, la résidence des poids et la répartition des experts. Un accès direct au matériel au niveau pilote constitue une piste de recherche distincte. Le chat local doit pouvoir servir de façade aux variantes testées.

## 1. Machine, modèle et serveur

| Élément | Configuration de référence |
|---|---|
| GPU | NVIDIA GeForce RTX 2060 Max‑Q, Turing `sm_75`, 6 144 Mio de VRAM dédiée |
| CPU | AMD Ryzen 9 4900HS, 8 cœurs / 16 threads, avec iGPU Radeon |
| RAM | 24 Gio installés, modules de 8 et 16 Gio à 3 200 MT/s, environ 23,42 Gio utilisables selon Windows |
| Système | Windows 11 Famille, build 26100, gestion GPU WDDM |
| Pilote NVIDIA vérifié | 616.64 |
| Moteur | `llama.cpp` 1.1.1-dev, build `b12987`, commit `ef708d40d`, binaires Windows x64 CUDA 12.4 et Vulkan déjà disponibles |
| Modèle principal | Qwen4‑35B‑A3B Unsloth, GGUF `UD-IQ2_XXS`, même quantification que le projet ThinkPad |
| Fichiers | 11,88 Go de poids principaux et 11,52 Go de table PLE `IQ4_NL`, soit 23,40 Go sur disque. Les deux fichiers ont passé leur vérification SHA‑256. |
| Table PLE | Table d’embeddings N-gram par couche de 20,5 milliards de paramètres, incluse dans les quelque 56,38 milliards de paramètres déclarés par le GGUF. Le moteur lit à la demande les lignes utiles via `mmap` et le mode de lecture différée. |
| Interface | Chat web intégré à `llama-server` sur `127.0.0.1:8081`. Serveur 4B sur le port 8080. |

[Projet ThinkPad](https://github.com/nbald/llama.cpp-qwen4-35b-thinkpad) · [GGUF Unsloth utilisé](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/85a51187d937d87d799be9a10fa30732ee31432c/UD-IQ2_XXS) · [Build llama.cpp b12987](https://github.com/ggml-org/llama.cpp/releases/tag/b12987)

Le lanceur [Start-Qwen.ps1](<C:/Users/andre/Documents/Codex/2026-12-04/https-github-com-nbald-llama-cpp/Start-Qwen.ps1>) configure le 35B avec **CUDA, 8 threads, Flash Attention, un seul slot, 73 728 jetons, cache KV K/V `q8_0`, micro-lots de 256 et placement `--fit` avec une cible de 512 Mio de marge VRAM**. Le cache des prompts est plafonné à 512 Mio. Le serveur passe en veille après 300 secondes d’inactivité. Le template du modèle règle le raisonnement par défaut sur `high`, avec un budget serveur de 2 048 jetons de raisonnement par réponse. Le modèle déclare une capacité de 1 048 576 jetons dans ses métadonnées.

Redémarrage du serveur de référence depuis ce dossier, lorsque le port est libre.

```powershell
& 'C:\Users\andre\Documents\Codex\2026-12-04\https-github-com-nbald-llama-cpp\Start-Qwen.ps1' -Model 35B -Backend cuda -Port 8081
```

Le ThinkPad utilisait un Core Ultra 7 155U, 32 Go et un iGPU Intel sous Debian, avec un fork Vulkan. Il rapporte **7,15 jetons/s sur `tg128`** pour cette quantification. Le premier `tg128` sur notre machine a donné **18,60 jetons/s avec RTX + RAM** et **8,44 sur le CPU seul**. Cet écart donne un point de repère pour les deux systèmes, chacun avec son propre moteur et sa propre configuration. [Mesures ThinkPad](https://github.com/nbald/llama.cpp-qwen4-35b-thinkpad#measured-results-thinkpad-x1-carbon-gen-12) · [Mesure locale CUDA](results/initial-20261204/35B-cuda-measured.json) · [Mesure locale CPU](results/initial-20261204/35B-cpu-measured.json)

## 2. Mesures et décisions déjà prises

### Premiers essais

| Modèle et mode | Préremplissage de 512 jetons | Génération de 128 jetons |
|---|---:|---:|
| Qwen3.5‑4B `Q4_K_M`, RTX CUDA | 1 479 jetons/s | 58,2 jetons/s |
| Qwen3.5‑4B `Q4_K_M`, RTX Vulkan | 1 557 jetons/s | 51,4 jetons/s |
| Qwen3.5‑4B `Q4_K_M`, CPU | 53 jetons/s | 7,0 jetons/s |
| Qwen4‑35B `UD-IQ2_XXS`, CUDA + RAM, contexte 4 096 | 291 jetons/s | 18,6 jetons/s |
| Qwen4‑35B `UD-IQ2_XXS`, CPU, contexte minimal adapté au test | 36,8 jetons/s | 8,4 jetons/s |

[Mesures 4B CUDA](results/initial-20261204/4B-cuda-measured.json) · [Mesures 4B Vulkan](results/initial-20261204/4B-vulkan-measured.json) · [Mesures 4B CPU](results/initial-20261204/4B-cpu-measured.json)

Le 4B tenait intégralement sur la RTX, avec 33 couches déchargées. Lors d’un essai en français, il a identifié le bon disque source comme goulot et s’est trompé sur le temps de copie. Le 35B a donné **environ 167 secondes pour 20 Go à 120 Mo/s**, avec une réponse produite en 7 secondes après chargement du modèle. Ce cas sert de test fonctionnel élémentaire. [Réponse 4B](results/initial-20261204/chat-4b-sample.json) · [Réponse 35B](results/initial-20261204/chat-35b-sample.json)

### Contexte et débit du 35B

À **4 096 jetons**, un échange réel a rempli la fenêtre en mode raisonnement et a été tronqué à 4 095 jetons. Le serveur est ensuite passé à **147 456 jetons avec KV `q8_0`**. Il a retrouvé un code placé au début d’un prompt de **9 133 jetons**. La RAM disponible observée pendant les essais était d’environ **2,3 à 3,1 Gio**. La réception du serveur à cette taille confirme la capacité configurée et le test de recherche confirme le résultat à 9 133 jetons.

Le débit était descendu à **10,3 jetons/s sur un essai court** et **8,1 jetons/s sur un échange de 3 755 jetons générés** avec ce grand contexte. Un échange long à 4 K avait déjà donné **11,6 jetons/s**. Le contexte effectivement occupé, le placement CPU/GPU et la charge système peuvent tous jouer. L’estimateur `llama-fit-params` indiquait environ **1,7 Gio de poids GPU en moins** à 147 456 jetons par rapport à la simulation à 4 096 jetons, avec une place accrue pour le KV sur la RTX. Ces valeurs sont des estimations de placement, et les débits des échanges sont des observations de bout en bout sur des charges différentes. [Test de recherche à 9 133 jetons](results/initial-20261204/chat-35b-expanded-test.json) · [Traces du serveur 4 K](results/initial-20261204/chat-35b.err.log) · [Traces du serveur 144 K](results/initial-20261204/chat-35b-expanded.err.log)

La série suivante a utilisé deux prompts fixes, l’un d’analyse en mode raisonnement et l’autre de code en mode direct. Chaque essai générait 160 jetons après un échauffement. Les valeurs sont le débit agrégé sur ces deux prompts. La fenêtre indique la **capacité allouée**. Les deux prompts de cette série occupent respectivement **176 et 111 jetons** au départ.

| Fenêtre | Backend et cache KV | Génération |
|---:|---|---:|
| 4 096 | CUDA standard, f16 | 20,36 jetons/s |
| 4 096 | CUDA, prédiction MTP intégrée, f16 | 16,66 jetons/s |
| 4 096 | Vulkan standard, f16 | 15,28 jetons/s |
| 16 384 | CUDA standard, f16 | 20,53 jetons/s |
| 32 768 | CUDA standard, `q8_0` | 20,46 jetons/s |
| 65 536 | CUDA standard, `q8_0`, meilleur réglage essayé | 19,83 jetons/s |
| **73 728** | **CUDA standard, `q8_0`, réglage actuel** | **20,00 jetons/s** |
| 81 920 | CUDA standard, `q8_0` | 19,20 jetons/s |
| 98 304 | CUDA standard, `q8_0` | 18,53 jetons/s |
| 131 072 | CUDA standard, `q8_0` | 17,69 jetons/s |

![Débit mesuré selon la fenêtre configurée, avec le seuil de 95 % et le réglage de 72 K](results/initial-20261204/debit-contexte-qwen4.png)

Le **72 K** est le plus grand palier essayé à **au moins 95 %** du meilleur débit de la série. Il conserve environ **97 %** de ce débit. Le serveur remis en ligne a généré **512 jetons à 19,25 jetons/s** sur le prompt d’analyse. Aux deux prompts courts, Vulkan et MTP étaient derrière CUDA standard. À 64 K, la combinaison 6 threads et micro-lots de 256 est descendue à **18,35 jetons/s**. Les réglages de placement et de micro-lots différaient aussi selon les essais, ce qui empêche d’isoler l’effet du nombre de threads dans cette mesure. [Mesure 72 K](results/initial-20261204/speed35-cuda-none-73728-q8_0-t8-m512-ub256.json) · [Contrôle sur le chat](results/initial-20261204/chat-35b-speed-check.json) · [Mesure 6 threads](results/initial-20261204/speed35-cuda-none-65536-q8_0-t6-m640-ub256.json)

## 3. Pistes techniques à évaluer

| Piste | Ce qu’on sait | Expérience à faire sur ce PC |
|---|---|---|
| **Cache des experts MoE** | Notre binaire expose déjà `--moe-cache-mib` et `--moe-cache-cpu-share`. Le cache peut réutiliser en VRAM des experts dont les poids sont en RAM. Les experts absents du cache peuvent être transférés ou calculés côté CPU selon le réglage. | Comparer un placement fixe sans cache et avec cache. Réserver la place du cache dans le budget total GPU. Mesurer les accès servis, les transferts, le débit à chaud et le préremplissage. |
| **Placement des experts et ordonnanceur CPU** | Sur un autre PC sous Windows, un fork Qwen3.6‑35B a mesuré **35,1 → 49,9 jetons/s** sur une 2060 SUPER de 8 Go. La majeure partie du gain est venue du nombre de threads et de leur mode d’attente. Notre Ryzen a déjà 8 threads de génération pour 8 cœurs physiques. | Comparer `--poll 0` au réglage de référence avec 8 threads. Puis faire varier les threads ou le placement des experts séparément. Utiliser `-ncmoe` ou des surcharges de tenseurs explicites pour garder une répartition comparable entre essais. |
| **Noyaux GPU spécialisés Turing** | Le même fork a fusionné de petites opérations et modifié la disposition de certains poids quantifiés. Les gains sont propres à ses opérations, ses quants et son matériel. Le ThinkPad montre aussi ce qu’un patch ciblé d’un backend peut apporter à une architecture précise. | Profiler notre Qwen4 en décodage unitaire. Choisir une seule opération ou chaîne d’opérations récurrente qui pèse réellement sur le chemin critique. Mesurer le patch avec le même binaire recompilé comme témoin. |
| **Cache KV plus compact** | Des forks comme `llama-tq` publient des essais sur Turing avec des caches KV spécialisés. Le support de notre architecture Qwen4 et les résultats sur un seul GPU de 6 Gio restent à vérifier. | Évaluer après le cache d’experts. Mesurer le rappel dans un long document, la VRAM gagnée, l’effet sur le placement des experts et les vitesses de préremplissage et de génération. |
| **Pilote communautaire** | `nvdriver` est une réécriture du pilote noyau NVIDIA pour Linux qui vise la compatibilité CUDA. Les chiffres publiés qui correspondent à l’annonce sont **+26,8 % de bande passante HBM2** et **+12,3 % de préremplissage llama.cpp** sur une Tesla V100. La matrice du projet liste la série RTX 20 comme cible et laisse vide sa validation matérielle. | Traiter ce résultat comme un point de recherche sur le pilote. Rechercher une validation Turing et une mesure de génération avant d’en tirer une hypothèse chiffrée pour notre portable. |

[Cache MoE dans notre version](https://github.com/ggml-org/llama.cpp/blob/b12987/docs/moe-cache.md) · [Fork Windows RTX 2060 SUPER](https://github.com/rorshopping/qwen36-a3b-8gb-decode) · [Benchmarks llama-tq](https://llama-tq.com/docs/benchmarks) · [Projet nvdriver et matrice des GPU](https://github.com/nvdriver/nvdriver)

## 4. Plan de tests

### Reproduire et instrumenter la référence

1. Rejouer le test CUDA standard à 73 728 jetons avec le modèle local. Le script [measure-qwen35.py](<C:/Users/andre/Documents/Codex/2026-12-04/https-github-com-nbald-llama-cpp/downloads/measure-qwen35.py>) démarre un serveur temporaire sur le port **8091**, l’échauffe, mesure ses deux prompts puis l’arrête. Relever les ressources des autres applications avant le test. Le chat 35B doit libérer sa VRAM pour obtenir une mesure comparable. Archiver les JSON existants avant de relancer une combinaison identique, car le script réutilise le nom du fichier de résultat.

   ```powershell
   python -u 'C:\Users\andre\Documents\Codex\2026-12-04\https-github-com-nbald-llama-cpp\downloads\measure-qwen35.py' cuda:none:73728 --cache q8_0 --ubatch 256 --margin 512 --threads 8
   ```

2. Conserver deux charges courtes pour le tri, puis ajouter des préfixes reproductibles réellement occupés de **8 192, 32 768 et environ 65 536 jetons**. Vérifier la longueur après tokenisation. Générer 512 jetons pour les candidats finalistes. Tester aussi le cas où l’historique est réutilisé. Garder fixes le modèle, la quantification, les entrées, la limite de sortie, les paramètres d’échantillonnage et le mode de raisonnement.
3. Enregistrer pour chaque exécution le commit, la commande, le pilote, les jetons d’entrée et de sortie, le débit de préremplissage, le délai jusqu’au premier jeton, le débit de génération et son évolution pendant la réponse. Relever la VRAM dédiée et partagée, la RAM disponible et engagée, les défauts de page, les températures et les fréquences. Relever le placement effectif des tenseurs et du KV. Les estimations de `--fit` et le pourcentage global d’utilisation GPU servent à orienter le profilage.

### Trier les variantes

| Ordre | Comparaison | Variable à isoler |
|---:|---|---|
| 1 | Référence `--fit` contre placement MoE explicite, cache à 0 | Coût et gain du changement de placement |
| 2 | Placement explicite, cache 0, 256, 512 puis 1 024 Mio si la mémoire le permet | Débit de génération à froid puis à chaud, taux de réutilisation et pression VRAM |
| 3 | Meilleure taille de cache, part CPU de 0, 0,5 puis 0,95 | Calcul CPU des experts absents contre transfert à la RTX |
| 4 | Même modèle et placement, 8 threads et attente par défaut contre 8 threads et `--poll 0` | Coût des barrières et de l’attente côté CPU |
| 5 | Meilleurs candidats à 72 K, puis contexte étendu par paliers | Contexte exploitable à débit comparable, sur des préfixes réellement longs |

L’outil upstream `scripts/moe-cache-tune.py`, présent dans le dépôt source, peut orienter le balayage. Comparer les meilleurs résultats avec le même binaire et des exécutions alternées A/B. Garder les mesures brutes et répéter les finalistes au moins trois fois pour estimer leur dispersion. Traiter un écart de l’ordre de cette dispersion comme indécis. [Méthode de tuning du cache MoE](https://github.com/ggml-org/llama.cpp/blob/b12987/docs/moe-cache.md#picking-the-arguments)

### Profiler, modifier et vérifier

- Capturer quelques dizaines de jetons une fois le modèle chaud, avec une timeline CPU/GPU sous Nsight Systems ou un outil de profilage Windows adapté. Repérer le temps par jeton dans le calcul des experts CPU, les copies hôte–GPU, les attentes, les lancements de noyaux, l’attention et les lectures PLE. Utiliser les runs sans trace pour juger le débit. [Guide Nsight Systems](https://docs.nvidia.com/nsight-systems/UserGuide/index.html)
- Comparer chaque patch à une compilation locale du même commit sans patch. CMake et Ninja sont visibles sur ce PC. `nvcc`, `cl` et `nsys` n’étaient pas résolus dans le shell lors du relevé. Vérifier le compilateur hôte, le SDK Windows et le toolkit CUDA compatibles avant de lancer une compilation. Le pilote et les DLL d’exécution sont déjà présents.
- Contrôler la suite de jetons en décodage glouton sur plusieurs prompts fixes pour les changements destinés à conserver les calculs à l’identique. Pour un nouveau KV ou des calculs approximatifs, ajouter un test de rappel à plusieurs positions dans un long texte, des réponses vérifiables en français et un test de code. Tester aussi l’annulation, la reprise après veille et deux requêtes successives.
- Retenir un gain s’il se retrouve sur les prompts courts et si les longs préfixes restent utilisables. À **24 jetons/s pour une charge comparable**, l’objectif de +20 % est atteint. Garder une marge mémoire, surveiller la mémoire GPU partagée et la pagination, puis mesurer le plus grand contexte qui préserve le débit cible. Le seuil de **95 %** de la meilleure configuration sert de point de départ pour l’arbitrage.

## 5. Proposition d’interface bare metal

Le terme couvre ici deux niveaux de développement. Un backend en espace utilisateur peut prendre la main sur les allocations GPU, les files d’exécution, les transferts et les noyaux spécialisés. Avec CUDA Driver API, il passe par le pilote NVIDIA. Avec Vulkan compute, il utilise une autre API de calcul sous le même modèle de pilotes Windows. L’accès direct au périphérique au niveau pilote relève d’un projet système, avec la gestion de la mémoire, les interruptions, la récupération après erreur et l’intégration WDDM. [CUDA Driver API](https://docs.nvidia.com/cuda/cuda-driver-api/index.html) · [Architecture WDDM](https://learn.microsoft.com/en-us/windows-hardware/drivers/display/windows-vista-display-driver-model-design-guide)

```mermaid
flowchart TD
    U["Chat local / API HTTP"] --> E["Service d’inférence et streaming"]
    E --> G["Graphe Qwen4, tokenisation et format de chat"]
    G --> R["Backend de référence ou backend spécialisé"]
    R --> P["Placement des experts, cache KV et budget RAM / VRAM"]
    P --> C["Ryzen · experts en RAM et lecture PLE"]
    P --> D["RTX Turing · transferts et noyaux GPU"]
    D --> W["CUDA Driver API ou Vulkan compute · pilote Windows"]
```

**Prototype sur Windows.** Faire un fork de `llama.cpp` ou une extension du backend GGML autour de la partie profilée. Réutiliser le chargement GGUF, le tokenizer, les formats de chat et l’implémentation du graphe Qwen4, notamment le routage MoE, la lecture différée PLE et les états d’attention. Commencer par une requête à la fois sur un seul GPU, avec une seule quantification et un contrôle explicite du budget mémoire. Le backend standard sert de référence pour une opération absente du prototype.

**Contrat d’exécution.** L’interface interne doit pouvoir charger les deux fichiers, préparer une session avec une fenêtre et un budget, préremplir un préfixe, exécuter un pas de décodage, annuler, libérer les ressources et exposer ses mesures. Le gestionnaire de placement décide quels experts restent en RAM, lesquels occupent les slots du cache GPU et quand une copie vaut mieux qu’un calcul CPU. Si le profilage révèle un coût de synchronisation élevé, tester le recouvrement des copies et du calcul avec une seule modification mesurable. Les compteurs de résidence et de transfert doivent rester visibles pendant l’expérience.

**Interface utilisateur.** Raccorder le prototype à l’API locale du chat en conservant le streaming et l’annulation. Afficher la fenêtre configurée, les jetons utilisés et le débit de génération. La mesure de performance doit aussi fonctionner en ligne de commande avec les mêmes entrées et les mêmes compteurs, ce qui permet de tester le moteur indépendamment du navigateur.

**Suite si l’objectif exige un backend sans CUDA.** Prototyper le noyau dominant avec Vulkan compute, puis le comparer au noyau CUDA Turing sur les mêmes données et avec les mêmes résultats attendus. La piste d’un pilote direct peut être étudiée séparément sur un environnement Linux de test adapté. Son évaluation doit d’abord établir le support de la RTX 2060 Max‑Q et quantifier le coût du pilote dans notre charge.

## 6. Reprise dans le nouveau projet Codex

Le dossier historique du lanceur est `C:\Users\andre\Documents\Codex\2026-12-04\https-github-com-nbald-llama-cpp`. Les fichiers utiles sont [le lanceur](<C:/Users/andre/Documents/Codex/2026-12-04/https-github-com-nbald-llama-cpp/Start-Qwen.ps1>), [le benchmark synthétique](<C:/Users/andre/Documents/Codex/2026-12-04/https-github-com-nbald-llama-cpp/Benchmark-Qwen.ps1>), [le benchmark HTTP](<C:/Users/andre/Documents/Codex/2026-12-04/https-github-com-nbald-llama-cpp/downloads/measure-qwen35.py>), les GGUF dans `models/UD-IQ2_XXS/` et les mesures brutes dans `results/initial-20261204/`. Le harness HTTP utilise Python et `requests`. Les deux GGUF pèsent ensemble 23,4 Go. Un nouveau dépôt peut référencer leur emplacement local.

**Première mission à donner à Codex**

> Reprends ce rapport et reproduis les 20 jetons/s du Qwen4‑35B UD-IQ2_XXS à 73 728 jetons sur la RTX 2060 Max‑Q. Compare le placement actuel et le cache d’experts MoE avec les mêmes prompts, puis valide les meilleures configurations sur des préfixes réellement longs. Si le cache et le réglage des threads plafonnent, profile le chemin critique et propose un premier patch isolé pour le backend bare metal. Donne les mesures brutes, la comparaison A/B et le contexte maximal qui préserve le débit retenu.


