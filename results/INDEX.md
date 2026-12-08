# Index des résultats bruts

Les noms horodatés gardent l'ordre des campagnes. Les JSON et journaux de chaque dossier contiennent les commandes et les temps bruts. Ne pas comparer des débits issus de charges ou de températures différentes sans témoin proche.

| Série | Emplacement et intérêt |
|---|---|
| Démarrage du projet | [initial-20261204](initial-20261204/) : copie des 63 fichiers du dossier historique, liés dans le rapport initial |
| Gain du placement/cache | [campagne-20261205T002417Z](campagne-20261205T002417Z/) : A/B alterné, 20,06 → 25,41 jetons/s |
| Comparaison de modèles | `modeles-*` et `decode-20261205*` : débit, justesse et contextes occupés |
| Profil GPU | [profil-20261205T164724Z](profil-20261205T164724Z/) : trace Nsight, SQLite et décomposition |
| Profil CPU | [cpu-20261206T012709Z](cpu-20261206T012709Z/) et [experts-20261206T110628Z](experts-20261206T110628Z/) : Very Sleepy et compteurs GGML |
| Ajustement des threads | `threads-*`, `ab-threads-*` : tri et répétitions alternées |
| Part CPU des absences du cache | `share-*`, `ab-share-*` : tri et contrôle à 512 jetons |
| Profil actif | [deux prompts](20261206T014849Z-82tg3j_y.json) et [document 8 K](chat-optimise-8192.json) |
| Marge VRAM | `placement-cache-*`, `placement-validation-*`, [document 8 K](placement-long-20261206T111042Z/result.json) |
| Fusion GPU | `fusion-smoke-*` : attente de VRAM expirée, **aucun A/B de débit encore réalisé** |

Les méthodes, limites et décisions sont regroupées dans [REPRISE-PROJET.md](../REPRISE-PROJET.md).
