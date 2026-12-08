"""Spéculation n-gram : réécriture de code (la réponse recopie l'entrée) et prompt ordinaire.

    python scripts/banc_ngram.py --variante "N=--spec-type ngram-mod" --ordre P N N P

Chaque passage démarre un serveur d'essai (port 8091) avec le profil de production
(`banc.PROD`) plus les surcharges de la variante, puis mesure deux réponses greedy :
`reecriture` (un fichier Python à recopier avec une modification ponctuelle) et `prose`.
"""
import argparse
from datetime import datetime, timezone
import json
import os
import shlex
import subprocess
import time

import requests

import banc
from campagne import ROOT, gpu, save

URL = "http://127.0.0.1:8091"
CODE = (ROOT / "scripts" / "taches.py").read_text(encoding="utf-8").splitlines()[:90]
PROMPTS = {
    "reecriture": ("Voici un fichier Python. Renvoie-le **en entier**, inchangé, sauf une modification : "
                   "renomme partout la fonction `main` en `lancer`. Réponds uniquement par le code, "
                   "dans un seul bloc.\n\n```python\n" + "\n".join(CODE) + "\n```"),
    "prose": "Explique en 6 paragraphes comment fonctionne un cache LRU et quand préférer LFU.",
}


def command(extra):
    return [str(banc.SOURCE / "llama-cuda/llama-server.exe"), "-m", banc.MODELS["gsq3xxs"], "--device", "CUDA0",
            "-c", "73728", "--lazy-mode", "on", "--cache-ram", "0", "--reasoning-budget", "2048", "-t", "12",
            "-np", "1", "-fa", "on", "--fit", "off", "-ngl", "99",
            "--moe-cache-cpu-share", "0.95", "--host", "127.0.0.1", "--port", "8091",
            *shlex.split(banc.PROD.replace("-ncmoe - ", "")), *shlex.split(extra)]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--variante", action="append", default=[], help="NOM=surcharges")
    p.add_argument("--ordre", nargs="+", required=True)
    p.add_argument("--jetons", type=int, default=1400)
    a = p.parse_args()
    variants = {"P": ""} | dict(v.split("=", 1) for v in a.variante)
    out = ROOT / "results" / datetime.now(timezone.utc).strftime("ngram-%Y%m%dT%H%M%SZ")
    out.mkdir()
    s = requests.Session()
    s.trust_env = False
    rows = []
    for i, name in enumerate(a.ordre):
        cmd = command(variants[name])
        log = (out / f"{i}-{name}.log").open("wb")
        srv = subprocess.Popen(cmd, cwd=banc.SOURCE, stdout=log, stderr=subprocess.STDOUT,
                               creationflags=subprocess.CREATE_NO_WINDOW)
        try:
            for _ in range(300):
                if srv.poll() is not None:
                    raise RuntimeError(f"{name}: arrêt {srv.returncode}")
                try:
                    if s.get(URL + "/health", timeout=1).ok:
                        break
                except requests.RequestException:
                    pass
                time.sleep(1)
            row = {"label": f"{i}-{name}", "flags": variants[name], "vram": gpu()}
            for key, prompt in PROMPTS.items():
                r = s.post(URL + "/v1/chat/completions", json={
                    "messages": [{"role": "user", "content": prompt}], "max_tokens": a.jetons,
                    "temperature": 0, "cache_prompt": False,
                    "chat_template_kwargs": {"enable_thinking": False}}, timeout=900).json()
                t = r["timings"]
                row[key] = {"decode": t["predicted_per_second"], "n": t["predicted_n"],
                            "prefill_ms": t["prompt_ms"], "draft_n": t.get("draft_n"),
                            "draft_ok": t.get("draft_n_accepted"),
                            "texte": r["choices"][0]["message"]["content"]}
            rows.append(row)
            print(row["label"], {k: (round(row[k]["decode"], 2), row[k]["n"], row[k]["draft_n"], row[k]["draft_ok"])
                                 for k in PROMPTS}, flush=True)
        finally:
            srv.terminate()
            srv.wait(30)
            log.close()
        save(out / f"{i}-{name}.json", row)
    print(out)


if __name__ == "__main__":
    main()
