# Profil CPU et GPU du décodage Qwen4‑35B sur RTX 2060 Max‑Q

## Capture effectuée

Le serveur de test utilise le GGUF Qwen4‑35B‑A3B IQ2_XXS, llama.cpp b12987, 73 728 jetons configurés, 8 threads, K/V q8_0, Flash Attention, 36 couches d’experts côté CPU, 1 024 Mio de cache GPU et une part CPU de 0,95 pour les absences du cache. La trace Nsight Systems 2026.5.2 enregistre CUDA avec les nœuds du graphe visibles. Le prompt de code en mode direct produit 96 jetons après échauffement. Les 96 retours de logits GPU vers CPU délimitent 95 pas de décodage complets. [Commande et réponses](results/profil-20261205T164724Z/) · [Trace Nsight](results/profil-20261205T164724Z/decode.nsys-rep) · [Analyse reproductible](scripts/analyser_trace.py)

| Activité moyenne par pas dans la trace | Durée |
|---|---:|
| Pas complet délimité par deux retours de logits | 72,86 ms |
| Au moins un noyau GPU en cours | 35,46 ms |
| Copie ou remplissage GPU hors noyau | 1,80 ms |
| Aucune activité GPU CUDA enregistrée | 35,60 ms |

Le GPU exécute environ **2 631 noyaux**, **220 copies** et le CPU fait environ **510 appels CUDA** par jeton dans cette capture. Les appels `cudaStreamSynchronize` représentent 31,6 ms par pas en temps de paroi cumulé, dont 27,1 ms chevauchent une activité GPU. Il serait donc incorrect d’ajouter ces 31,6 ms à la durée des noyaux. Parmi les intervalles sans activité GPU enregistrée, 23,3 ms viennent de pauses de 0,1 à 1 ms et 8,1 ms de pauses de moins de 0,1 ms. Les intervalles d’au moins 1 ms cumulent 4,1 ms. [Mesures détaillées](results/profil-20261205T164724Z/decomposition.json)

Le noyau **`mul_mat_vec_q`** totalise 17,06 ms de temps GPU cumulé par pas, sur environ 483 appels par jeton. Viennent ensuite `quantize_q8_1` avec 2,53 ms, `gated_delta_net_cuda` avec 2,01 ms et `mul_mat_vec_f` avec 1,63 ms. Ces temps de noyau sont des sommes et peuvent se chevaucher entre flux. Le décodeur mobilise aussi le CPU. Lors d’un contrôle sans Nsight, le processus a consommé 5,8 secondes CPU par seconde de paroi sur les deux prompts courts. Le débit était de 19,16 jetons/s à cet instant. [Témoin sans capture](results/decode-20261206T011759Z/Q4-0-l36-m1024-t8.json)

## Portée de la mesure

La capture ajoute un surcoût important. Le prompt tracé est passé de 10,94 à 13,73 jetons/s entre le passage avant trace et la capture. Le passage suivant a donné 16,68 jetons/s. Ces variations sont trop grandes pour transformer les 72,86 ms mesurées sous trace en pourcentages prédictifs à 25 jetons/s. La campagne A/B antérieure reste la référence du meilleur débit, avec une médiane de 25,41 jetons/s et 39,36 ms par jeton. Le nouveau témoin à 19,16 jetons/s confirme que la charge de la machine varie entre sessions. [Mesures avant, pendant et après capture](results/profil-20261205T164724Z/) · [A/B antérieur](results/campagne-20261205T002417Z/synthese.json)

Nsight indique que les privilèges administrateur manquent pour son échantillonnage CPU. La trace capture néanmoins les appels CUDA, les noyaux et les transferts. Une seconde trace démarrée après plusieurs échauffements s’est arrêtée sans rapport exportable. Une capture CPU distincte a ensuite réussi avec Very Sleepy et fournit la répartition des piles OpenMP, pilote et attentes présentée plus bas. Les symboles de la DLL GGML restent trop partiels pour séparer les fonctions internes des experts et du routage. [Seconde capture](results/profil-20261205T165246Z/) · [Capture CPU](results/cpu-20261206T012709Z/)

## Décision technique

Les mesures désignent le CPU et les lancements GPU comme deux coûts à suivre avant un patch. `mul_mat_vec_q` occupe la plus grande part du travail GPU mesuré. Les milliers de lancements et les nombreuses pauses courtes suggèrent aussi un coût de coordination CPU–GPU. La trace ne suffit pas à choisir entre une modification de ce noyau, une fusion d’opérations ou le calcul des experts CPU. Un premier patch destiné à être évalué doit garder le même modèle, le même placement et le même binaire recompilé comme témoin. Il doit comparer le débit hors trace, le temps par jeton et la sortie gloutonne sur les prompts fixes. La prochaine mesure discriminante est une trace des piles CPU corrélée aux événements CUDA, réalisée avec les privilèges nécessaires ou avec une instrumentation locale du backend GGML.
## Capture CPU complémentaire du 6 décembre

Very Sleepy 0.91 a finalement produit une capture de 11 439 échantillons, prise pendant cinq secondes de décodage. La capture cumule le temps des piles de tous les threads. Elle retrouve **30,07 secondes** dans les piles actives OpenMP/GGML, soit environ **5,92 cœurs occupés** pendant la fenêtre, et **3,36 secondes** dans le pilote CUDA. Les piles en attente représentent 173,60 secondes cumulées sur de nombreux threads, y compris les threads de service. Ces durées sont des temps cumulés de threads et ne s’additionnent pas au temps de génération d’un jeton. Les symboles de la DLL GGML CPU sont partiels, ce qui empêche d’isoler le calcul d’experts des barrières OpenMP. [Capture CPU](results/cpu-20261206T012709Z/decode.sleepy) · [Décomposition](results/cpu-20261206T012709Z/cpu-decomposition.json) · [Analyse reproductible](scripts/analyser_cpu.py)

L’attribution aux fonctions internes des experts demande des symboles plus complets ou une instrumentation du moteur.

## Balayage des threads

À placement fixe et cache de 1 024 Mio, le premier tri a donné 24,39 jetons/s à 8 threads, 25,78 à 10, 26,13 à 12 et 24,49 à 16. Trois passages alternés par candidat confirment les médianes de **25,18** à 8 threads, **25,90** à 12 threads et **25,36** à 8 threads avec `--poll 0`. La variation entre passages est visible. Le gain médian des 12 threads est de **2,9 %** sur les deux prompts courts. Le réglage augmente l’occupation CPU. [Premier balayage](results/threads-20261206T012932Z/) · [Passages alternés](results/ab-threads-20261206T013231Z/)


## Validation à 512 jetons et activation du chat

Avec 512 jetons générés sur chacun des deux prompts, le passage à 12 threads donne **27,35 jetons/s**. Les deux témoins à 8 threads qui l’encadrent donnent **26,43 et 26,81 jetons/s**. La comparaison sur neuf passages courts reste la preuve la plus reproductible d’un petit gain, avec une médiane de 25,90 contre 25,18. [Contrôle 512 jetons](results/ab-threads-512-20261206T013632Z/) · [Comparaison alternée](results/ab-threads-20261206T013231Z/summary.json)

La fraction d’absences de cache calculées côté CPU a été balayée de 0,93 à 0,99. Les valeurs 0,98 et 0,99 ralentissent nettement le décodage. À 160 jetons, 0,93 devance 0,95 dans une courte série alternée. À 512 jetons, les deux sont pratiquement à égalité, avec environ 27,54 jetons/s pour 0,93 et 27,44 pour 0,95. Le chat conserve 0,95, valeur déjà validée sur les préfixes longs. [Balayage](results/share-20261206T013907Z/) · [Comparaison courte](results/ab-share-20261206T014157Z/) · [Comparaison 512 jetons](results/ab-share-512-20261206T014351Z/)

Le lanceur normal du chat 35B utilise désormais le placement fixe, le cache d’experts de 1 024 Mio, la part CPU de 0,95 et 12 threads sous CUDA. Le serveur du port 8081 a été redémarré alors que son slot était libre. Il signale 73 728 jetons configurés avec le build b12987. Sur le port du chat, les deux prompts courts donnent **26,13 jetons/s**. Le document de 8 192 jetons est prérempli en **38,00 s**, puis les 512 jetons de réponse sont générés à **26,55 jetons/s**. Le code placé au début est retrouvé. Le tour suivant réutilise 8 188 jetons. [Lanceur actif](<C:/Users/andre/Documents/Codex/2026-12-04/https-github-com-nbald-llama-cpp/Start-Qwen.ps1>) · [Mesure du chat](results/20261206T014849Z-82tg3j_y.json) · [Mesure du document](results/chat-optimise-8192.json)
