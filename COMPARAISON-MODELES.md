# Choix du modèle sur la RTX 2060 Max-Q

**Choix pour ce portable.** Qwen4 reste le meilleur compromis mesuré pour le raisonnement interactif. Le 4B est le choix rapide pour extraire une information vérifiable dans un document. Qwen3.6 ne double le débit dans aucun des cinq profils essayés. Avant un développement de moteur spécialisé, la mesure décisive serait une trace synchronisée CPU/GPU du décodage de Qwen4, capable d’expliquer une fraction importante des 39 ms par jeton.

## Ce que mesure le comparatif

Les essais utilisent la même RTX de 6 Gio, le même Ryzen 9 4900HS, le même serveur llama.cpp et une fenêtre configurée de 73 728 jetons. Chaque modèle conserve sa propre quantification. Le résultat décrit le couple modèle–quantification sur cette machine. Le 4B Q4_K_M tient entièrement sur le GPU. Les deux 35B utilisent aussi le CPU et la RAM.

Le test de débit génère 160 jetons sur chacun des deux prompts d’origine après échauffement. Le débit agrégé est la somme des jetons divisée par la somme des temps de génération du moteur. La mesure de justesse, distincte, laisse le modèle terminer sa réponse et chronomètre la requête HTTP complète à chaud. Elle comporte six exercices en français avec une réponse vérifiable : transfert, dépendances, alias de listes Python, chevauchements, permutations et gestion de stock. Le vérificateur accepte les blocs JSON entourés de triples accents graves. Une valeur correcte suivie d’une explication hors du JSON échoue au contrôle automatique. Une seule exécution par exercice et par condition, en décodage glouton.

## Raisonnement

| Configuration | Réponses acceptées | Temps médian par requête |
|---|---:|---:|
| Qwen4‑35B‑A3B IQ2_XXS, budget de réflexion 512 | 4/6 | 14,1 s |
| Qwen3.5‑4B Q4_K_M, budget de réflexion 512 | 1/6 | 9,9 s |
| Qwen3.6‑35B‑A3B IQ3_S, budget de réflexion 512 | 0/6 | 27,0 s |
| Qwen3.5‑4B Q4_K_M, budget de réflexion 1 024 | 2/6 | 18,9 s |
| Qwen4‑35B‑A3B IQ2_XXS, budget de réflexion 2 048 | 5/6 | 24,3 s |
| Qwen3.5‑4B Q4_K_M, budget de réflexion 2 048 | 5/6 | 37,3 s |
| Qwen3.6‑35B‑A3B IQ3_S, budget de réflexion 2 048 | 5/6 | 94,0 s |

Les budgets de 512 et 2 048 laissent jusqu’à 256 jetons supplémentaires pour formuler la réponse. Au budget de 2 048, le 4B échoue sur les permutations et le Qwen4 sur les listes Python. Avec un plafond global de 1 024 et un budget de raisonnement de 2 048, le 4B épuise les 1 024 jetons sur les six exercices avant de livrer une réponse visible. En mode direct, le 4B obtient 1/6 et le Qwen4 0/6. Ces six problèmes ciblent des erreurs de raisonnement courantes ; ils ne constituent pas un classement général des modèles. Les temps proviennent de passages successifs avec une charge système variable. [Cas et vérificateur](scripts/comparer_modeles.py) · [Essais initiaux](results/modeles-20261205T010304Z/) · [4B, budget 2 048](results/modeles-20261205T010702Z/) · [Budgets 512](results/modeles-20261205T105249Z/) · [Qwen4, budget 2 048](results/modeles-20261205T110624Z/)

Qwen3.6 échoue sur les permutations à 2 048. Le temps dépend aussi du nombre de jetons produits pour résoudre la même tâche. Au budget long, les médianes de sortie sont de 342,5 jetons pour Qwen4, 2 065,5 pour le 4B et 2065,5 pour Qwen3.6. Pour l’évaluation de justesse, Qwen3.6 utilisait le profil à 768 Mio. [Qwen3.6 à 512](results/modeles-20261205T113914Z/) · [Qwen3.6 à 2 048](results/modeles-20261205T114207Z/) · [4B à 1 024](results/modeles-20261205T112557Z/)

## Contexte occupé

Sur le registre synthétique de 32 768 jetons, le 4B retrouve le code du début, préremplit en **35,51 s** et génère 512 jetons à **34,95 jetons/s**. Le Qwen4 retrouve aussi le code, préremplit en **155,80 s** et génère à **19,91 jetons/s** lors de la campagne de référence. Les entrées et les longueurs de sortie suivent la même procédure ; ces deux essais ont eu lieu à des moments différents. La recherche d’un code à une position fixe ne teste pas le raisonnement sur un dossier entier. [Mesure du 4B](results/decode-20261205T110457Z/4B-long-32768.json) · [Mesure du Qwen4](results/campagne-20261205T002417Z/sortie512-cache1024-share95-32768.json)

## Portée des chiffres publiés

Le résultat de 49,86 jetons/s sur Qwen3.6‑35B‑A3B a été obtenu en Q4_K_M avec une RTX 2060 SUPER de 8 Go, un Ryzen 9600X avec AVX‑512 et 32 Go de DDR5‑6000. Le même système obtenait déjà 35,06 jetons/s avant ses optimisations. Sur le portable, le profil Qwen4 confirmé à 25,41 jetons/s consomme 39,36 ms par jeton. Pour atteindre 50 jetons/s, il faudrait récupérer environ 19,4 ms **sur le chemin critique de chaque jeton**. Les compteurs PCIe et les variations du nombre de threads ne suffisent pas à attribuer ce temps à un noyau. [Expérience du 9600X](https://github.com/rorshopping/qwen36-a3b-8gb-decode) · [A/B du portable](CAMPAGNE-RTX2060.md)

Si « Incling » désigne **Inkling 2 Mini**, sa fiche décrit trois passages dans les couches centrales, soit 5,4 milliards de paramètres actifs effectifs par jeton. Son GGUF Unsloth UD-Q4_K_M pèse environ 16,61 Go. Il s’agit d’un autre candidat hybride sur cette RTX. Son débit et sa justesse sur ce PC restent à mesurer. [Fiche du modèle](https://huggingface.co/thinkingmachines/Inkling-2-Mini) · [Poids GGUF](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF)
## Débit à chaud après téléchargement

| Modèle et profil | Génération agrégée, jetons/s |
|---|---:|
| Qwen3.5‑4B Q4_K_M entièrement sur la RTX | 57,10 |
| Qwen4‑35B‑A3B IQ2_XXS, profil confirmé à 36 couches CPU et 1 024 Mio de cache | 24,80 |
| Qwen3.6‑35B‑A3B IQ3_S, 36 couches CPU et 1 024 Mio de cache | 24,25 |
| Qwen3.6, 36 couches CPU et 768 Mio | 23,52 |
| Qwen3.6, 38 couches CPU et 1 536 Mio | 22,62 |
| Qwen3.6, 34 couches CPU et 768 Mio | 21,06 |
| Qwen3.6, placement automatique | 18,49 |

Un passage par profil dans cette série, huit threads, cache K/V q8_0, micro-lots de 256. Tous les profils à cache d’experts utilisent 0,95 de part CPU. À 8 192 jetons réellement occupés, le meilleur Qwen3.6 retrouve le code du registre et génère à 25,44 jetons/s après 60,26 s de préremplissage. Le Qwen4 avait atteint 25,45 jetons/s après 37,59 s et le 4B atteint 47,21 jetons/s après 6,36 s. Le meilleur Qwen3.6 rejoint le débit de Qwen4 à environ 2 % près. Cet écart ne justifie pas un classement fin. Le 4B génère ici environ 2,3 fois plus vite que Qwen4. [Témoin Qwen4](results/decode-20261205T113410Z/) · [Témoin 4B](results/decode-20261205T113445Z/) · [Cinq profils Qwen3.6](results/decode-20261205T113458Z/)

Pendant une série séparée sous charge, le témoin Qwen4 donne 11,93 puis 12,76 jetons/s en début et fin de balayage. Le 4B tient encore 57,60 jetons/s dans le passage suivant. Windows a signalé de la concurrence CPU et moins de 1 Gio de RAM libre à un instant du balayage. Les essais sur le nombre de threads et les lectures Qwen4 à 12 288 et 16 384 jetons effectués dans ces conditions ne permettent pas de redéfinir le seuil de débit à machine disponible. [Balayage sous charge](results/decode-20261205T105538Z/) · [Préfixes sous charge](results/campagne-20261205T110951Z/)

Le GGUF de Qwen3.6 IQ3_S occupe 13 676 723 168 octets. L’utilitaire précédent n’avait pas conservé le fichier assemblé. La reprise a vérifié le SHA‑256 avant installation dans le dossier `models` : `66a3ca888ce13482b40c333db2432c0ebde3a7b13754fc29f0c6f5e89703ec66`. La comparaison porte sur les trois configurations exécutables choisies pour le portable. Une autre quantification, un autre fork ou une autre longueur de contexte peuvent modifier le résultat. [Révision des poids](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-GGUF/tree/a483e9e6cbd595906af30beda3187c2663a1118c)
