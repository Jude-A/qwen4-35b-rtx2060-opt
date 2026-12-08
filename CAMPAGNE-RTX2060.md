# Qwen4‑35B sur RTX 2060 Max‑Q · Campagne du 5 décembre 2026

## Décodage interactif

À 73 728 jetons configurés, la médiane des trois passages A/B passe de **20,06 à 25,41 jetons/s** (+26,7 %). Le temps de génération moyen par jeton passe de **49,85 à 39,36 ms**. Le modèle et ses deux GGUF sont ceux du [rapport initial](RAPPORT-QWEN4-RTX2060.md).

| Configuration | Trois passages, jetons/s | VRAM libre après les prompts |
|---|---|---:|
| Placement automatique, marge demandée de 512 Mio | 19,98 · 20,08 · 20,06 | 835 Mio |
| Placement fixe, 36 couches d’experts sur CPU, cache de 1 024 Mio, part CPU de 0,95 | 25,41 · 25,40 · 25,41 | 255 Mio |

Les trois passages de chaque variante suivent l’ordre A–B–B–A–A–B sur le même PC. Chaque passage démarre un nouveau serveur et comprend un échauffement, puis les prompts français d’analyse (176 jetons) et de code (111 jetons), avec 160 jetons générés chacun. Le débit agrégé divise les jetons générés par la somme des temps de génération du moteur. Le gain apparaît sur les deux prompts. Les médianes par prompt sont respectivement de 24,97 et 25,55 jetons/s pour le candidat, contre 20,06 et 19,86 pour le témoin. [Mesures et journaux A/B](results/campagne-20261205T002417Z/)

## Effet du cache et des transferts

Avec les experts des 32 premières couches côté CPU, le premier tri a donné 17,80 jetons/s sans cache, 15,45 avec 256 Mio et 17,42 avec 512 Mio. Le dernier essai ne laissait que 86 Mio de VRAM libre en fin de passage. La série suivante place les experts de 36 couches côté CPU pour dégager de la place sur la RTX. [Premier tri](results/campagne-20261205T000136Z/)

| 36 couches côté CPU | Génération, jetons/s | Réception PCIe du GPU, Mo/s |
|---|---:|---:|
| Cache désactivé | 18,75 | 86 |
| Cache de 512 Mio, part CPU 0 | 20,21 | 3 732 |
| Cache de 512 Mio, part CPU 0,50 | 22,62 | 2 407 |
| Cache de 512 Mio, part CPU 0,95 | 23,66 | 457 |

La part CPU règle la fraction des absences du cache que le CPU calcule une fois le cache plein. Les chiffres PCIe sont les médianes des compteurs globaux NVML échantillonnés toutes les 0,5 s pendant les deux requêtes. Ils incluent le préremplissage. Cette série montre qu’à placement et taille de cache identiques, déplacer davantage de calcul d’experts vers le CPU réduit le trafic entrant et accélère la génération. Chaque ligne représente un passage. [Sans cache](results/campagne-20261205T002039Z/) · [Part 0](results/campagne-20261205T002111Z/) · [Part 0,50](results/campagne-20261205T002141Z/) · [Part 0,95](results/campagne-20261205T002209Z/)

Au tri des finalistes à part CPU 0,95, les caches de 512, 768 et 1 024 Mio ont livré respectivement 22,71, 24,68 et 25,06 jetons/s. Le palier de 768 Mio laissait 513 Mio de VRAM libre. À 512 Mio, passer à une part CPU de 1,00 a ramené le débit à 18,84 jetons/s. Ces essais de tri ont un passage chacun. Le candidat à 1 024 Mio a ensuite été répété face au témoin.

## Contexte occupé, rappel et latence

Sur les deux prompts courts poussés à 512 jetons de sortie chacun, le candidat atteint **26,66 jetons/s** et le témoin automatique **19,70**. La série suivante utilise un registre synthétique numéroté avec un code de contrôle au début. Le banc compte les jetons avec le tokenizer du serveur et vérifie le nombre évalué. Chaque requête génère 512 jetons sans réutiliser le préfixe précédent.

| Entrée évaluée | Génération, placement fixe 32 sans cache | Génération, candidat 36 avec cache | Préremplissage du candidat |
|---:|---:|---:|---:|
| 8 192 | 18,18 jetons/s | 25,45 jetons/s | 37,59 s |
| 20 480 | — | 23,19 jetons/s | 95,87 s |
| 32 768 | 16,41 jetons/s | 19,91 jetons/s | 155,80 s |
| 65 536 | 14,00 jetons/s | 17,04 jetons/s | 338,33 s |

Le palier intermédiaire à 20 480 jetons donne 23,19 jetons/s. Le plus grand préfixe mesuré à au moins 24 jetons/s est donc 8 192. Une mesure par taille avec cette charge ne détermine pas une limite exacte. [Contrôle intermédiaire et réutilisation de l’historique](results/campagne-20261205T004122Z/controle-cache1024-share95-20480.json)

Aux trois paliers communs, les deux configurations retrouvent le code dans les 100 premiers caractères. Les six réponses sont sans troncature. Le test porte sur un seul registre et une seule position de recherche. À 65 536 jetons, le candidat gagne environ 6,5 s sur la génération des 512 jetons mais consomme 35,5 s de plus pour préremplir le document. Sur cette première lecture, le coût total du moteur monte donc de **339 à 368 s**. [Mesures sans cache d’experts](results/campagne-20261205T000136Z/) · [Mesures du candidat](results/campagne-20261205T002417Z/)

Un contrôle distinct avec le placement automatique à 8 192 jetons donne 19,14 jetons/s. La première lecture prend 36,01 s de préremplissage. À la question suivante dans le même échange, le serveur réutilise 8 188 jetons, n’en évalue que 39 en 0,74 s et renvoie le bon code. Ces temps mesurent le travail du moteur. [Mesure des deux tours](results/campagne-20261205T002236Z/controle-fit-8192.json)

Pendant le préremplissage à 65 536 avec le candidat, un relevé Windows attribue au processus environ 5 317 Mio de mémoire GPU dédiée et 102 Mio partagée. Il reste 3 245 Mio de RAM système disponibles à cet instant. Les 255 Mio de VRAM libre relevés lors des passages A/B constituent une marge étroite pour un GPU qui sert aussi à l’affichage. [Relevé mémoire](results/campagne-20261205T002417Z/memoire-prefill-65536.json)

## Reproduire les essais

Depuis le dossier du projet, en présence des deux GGUF et de la distribution CUDA d’origine, cette commande reproduit le tri des finalistes, les répétitions A/B et la validation longue. Le script attend que le GPU soit disponible et écrit les commandes, les journaux et les réponses mesurées dans un nouveau sous-dossier de `results`.

```powershell
python -u .\scripts\campagne.py 'C:\Users\andre\Documents\Codex\2026-12-04\https-github-com-nbald-llama-cpp' --finalistes --cpu-layers 36
```

Le binaire est llama.cpp b12987, le pilote NVIDIA 616.64. Les réglages communs sont CUDA, 8 threads, un slot, Flash Attention, K/V q8_0, micro-lots de 256, lecture différée et cache de prompts en RAM à 0. Le delta du candidat est `--fit off -ngl 99 -ncmoe 36 --moe-cache-mib 1024 --moe-cache-cpu-share 0.95`. Les fichiers de commande contiennent le répertoire de travail et tous les arguments. [Banc de campagne](scripts/campagne.py) · [Commande exacte du candidat](results/campagne-20261205T002417Z/ab1-cache1024-share95-command.json)


