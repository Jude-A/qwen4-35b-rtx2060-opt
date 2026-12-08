# Scripts d'expérience

Lancer les scripts depuis la racine du projet, par exemple `python scripts/bench_chat.py --port 8081 --tokens 160`. Les scripts écrivent leurs résultats dans `results/`. Beaucoup démarrent un serveur temporaire sur 8091 et attendent une VRAM libre suffisante ; lire leur commande avant de les relancer.

| Usage | Scripts |
|---|---|
| Référence et campagne placement/cache | `bench_chat.py`, `campagne.py`, `comparer_decode.py` |
| Modèles et justesse | `comparer_modeles.py` |
| Threads et part CPU | `balayer_threads.py`, `comparer_threads_ab.py`, `comparer_threads_512.py`, `balayer_share.py`, `comparer_share_ab.py`, `comparer_share_512.py` |
| Profilage | `profiler_qwen.py`, `analyser_trace.py`, `profiler_cpu.py`, `analyser_cpu.py`, `profiler_experts.py` |
| Placement et marge VRAM | `balayer_placement_cache.py`, `valider_placement_cache.py`, `valider_long_cache.py` |
| Toolkit et fusion GPU | `prepare_cuda.py`, `comparer_fusion.py`, `executer_fusion_ab.py` |
| Modification du chat actif | `activer_chat_optimise.py` — historique, déjà utilisé pour les 12 threads ; vérifier les slots avant toute nouvelle exécution |

`executer_fusion_ab.py` peut arrêter temporairement les deux chats puis les relancer. **Il est préparé, mais n'a jamais été exécuté ni validé.** Les binaires A/B existent déjà ; la procédure et les limites sont dans [le guide de reprise](../REPRISE-PROJET.md).
