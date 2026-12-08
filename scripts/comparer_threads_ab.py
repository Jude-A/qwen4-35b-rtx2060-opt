"""Mesure alternée du nombre de threads et du mode d'attente."""
from datetime import datetime, timezone
from pathlib import Path
import json
import statistics
import time

import requests
from bench_chat import PROMPTS, chat
from campagne import ROOT, URL, gpu, save, server

source=Path(r"C:\Users\andre\Documents\Codex\2026-12-04\https-github-com-nbald-llama-cpp")
dest=ROOT/"results"/datetime.now(timezone.utc).strftime("ab-threads-%Y%m%dT%H%M%SZ")
dest.mkdir()
fixed=["--fit","off","-ngl","99","-ncmoe","36","--moe-cache-mib","1024","--moe-cache-cpu-share","0.95"]
options={"t8":["-t","8"],"t12":["-t","12"],"t8poll0":["-t","8","--poll","0"]}
order=["t8","t12","t8poll0","t12","t8poll0","t8","t8poll0","t8","t12"]
rates={key:[] for key in options}
with requests.Session() as session:
    session.trust_env=False
    for i,name in enumerate(order):
        label=f"{i}-{name}"
        with server(source,dest,label,fixed+options[name],session):
            chat(session,URL,"Bonjour",False,24)
            samples={key:chat(session,URL,prompt,thinking,160)
                     for key,prompt,thinking in PROMPTS}
            rate=320000/sum(sample["timings"]["predicted_ms"] for sample in samples.values())
            rates[name].append(rate)
            save(dest/(label+".json"),{"rate":rate,"gpu":gpu(),"samples":samples})
            print(label,round(rate,2),flush=True)
summary={"order":order,"rates":rates,"medians":{k:statistics.median(v) for k,v in rates.items()}}
save(dest/"summary.json",summary)
print(summary["medians"],flush=True)
