"""Compare le temps de réponse et la justesse des deux modèles locaux."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import time

import requests
from campagne import MODEL, ROOT, URL, save, server

CASES = [
    ("copie", "On transfère 18 Go décimaux. Source 80 Mo/s, destination 150 Mo/s. Après chaque tranche complète de 3 Go, sauf la dernière, pause de 4 secondes. Donne la durée totale en secondes.", 245),
    ("planning", "Projet à t=0. A dure 7 minutes. B dure 6 et peut commencer 3 minutes après le début de A. C dure 4 et attend A et B. D dure 2 et attend A. E dure 3 et attend C et D. Ressources indépendantes. À quelle minute finit E au plus tôt ?", 16),
    ("python", "En Python, a=[[0]]*3; b=a[:]; b[1].append(2); b[0]=[7]; a[2]+=[3]. Quelle est la valeur de [a,b] ?", [[[0,2,3]]*3, [[7],[0,2,3],[0,2,3]]]),
    ("intervalles", "Créneaux semi-ouverts de la forme [début,fin) : A(1,5), B(5,9), C(3,6), D(5,7), E(7,8). Combien de paires distinctes ont une intersection de durée strictement positive ?", 5),
    ("ordre", "Quatre colis J,K,L,M forment une file. K précède J. L est immédiatement après M. Il y a exactement un colis entre K et J. Donne toutes les files possibles sous forme de liste de chaînes sans espaces, en ordre alphabétique.", []),
    ("stock", "Stock initial 18. Chaque matin on livre 7 pièces, chaque soir on en reçoit 4. Le matin du 4e jour la livraison est doublée si le stock disponible le permet, sinon elle est annulée. Combien reste-t-il après la réception du soir du 4e jour ?", 13),
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--q36", action="store_true", help="Mesure Qwen3.6 seul dans le même protocole.")
    parser.add_argument("--cpu-layers", type=int, default=36)
    parser.add_argument("--cache-mib", type=int, default=768)
    parser.add_argument("--reprise-4b", type=Path, help="Rejoue les réponses 4B interrompues à 1024 avec 2304 jetons.")
    parser.add_argument("--budget", type=int, help="Compare le raisonnement avec ce budget et 256 jetons pour répondre.")
    parser.add_argument("--seul", choices=["35B", "4B"], help="Limite la campagne à ce modèle local.")
    args = parser.parse_args()
    directory = ROOT / "results" / datetime.now(timezone.utc).strftime("modeles-%Y%m%dT%H%M%SZ")
    directory.mkdir()
    with requests.Session() as session:
        session.trust_env = False
        models = (
            ("35B", MODEL, ["--fit","off","-ngl","99","-ncmoe","36","--moe-cache-mib","1024","--moe-cache-cpu-share","0.95"]),
            ("4B", "models/Qwen3.5-4B-Q4_K_M.gguf", ["--fit","off","-ngl","99"]),
        )
        if args.reprise_4b:
            models = [models[1]]
        if args.q36:
            path = ROOT / "models/Qwen3.6-35B-A3B-UD-IQ3_S.gguf"
            flags = ["--fit", "off", "-ngl", "99", "-ncmoe", str(args.cpu_layers),
                     "--moe-cache-mib", str(args.cache_mib), "--moe-cache-cpu-share", "0.95"]
            models = [("Q36", str(path), flags)]
        if args.seul:
            models = [entry for entry in models if entry[0] == args.seul]
        for name, model, flags in models:
            if args.budget is not None:
                flags = [*flags, "--reasoning-budget", str(args.budget)]
            with server(args.source, directory, name, flags, session, model=model):
                def query(prompt, thinking, limit):
                    r = session.post(URL+"/v1/chat/completions", json={
                        "messages":[{"role":"user","content":prompt}],
                        "temperature":0, "seed":42, "cache_prompt":False, "max_tokens":limit,
                        "chat_template_kwargs":{"enable_thinking":thinking}
                    }, timeout=180)
                    r.raise_for_status()
                    return r.json()

                query("Réponds oui.", False, 8)
                for thinking in ((True,) if args.reprise_4b or args.budget is not None else (False, True)):
                    for case, prompt, expected in CASES:
                        limit = 1024 if args.budget is None else args.budget + 256
                        if args.reprise_4b:
                            previous = json.loads((args.reprise_4b / f"4B-1-{case}.json").read_text(encoding="utf-8"))
                            if previous["raw"]["choices"][0]["finish_reason"] != "length":
                                continue
                            limit = 2304
                        start = time.monotonic()
                        raw = query(prompt + ' Réponds uniquement en JSON avec la clé "résultat".', thinking, limit)
                        elapsed = time.monotonic() - start
                        choice = raw["choices"][0]
                        answer = (choice["message"].get("content") or "").strip()
                        try:
                            parsed = json.loads(answer.removeprefix("```json").removeprefix("```").removesuffix("```").strip())
                            ok = parsed["résultat"] == expected
                        except (TypeError, KeyError, ValueError):
                            ok = False
                        save(directory/f"{name}-{int(thinking)}-{case}.json",
                             {"case":case,"prompt":prompt,"expected":expected,"correct":ok,
                              "seconds":elapsed,"raw":raw})
                        print(name, thinking, case, ok, round(elapsed,1), flush=True)


if __name__ == "__main__":
    main()




