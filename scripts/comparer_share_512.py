"""Balayage de la fraction des absences du cache calculée sur le CPU."""
from datetime import datetime, timezone
from pathlib import Path
import statistics
import requests
from bench_chat import PROMPTS, chat
from campagne import ROOT, URL, gpu, save, server

source=Path(r"C:\Users\andre\Documents\Codex\2026-12-04\https-github-com-nbald-llama-cpp")
dest=ROOT/"results"/datetime.now(timezone.utc).strftime("ab-share-512-%Y%m%dT%H%M%SZ")
dest.mkdir()
fixed=["--fit","off","-ngl","99","-ncmoe","36","--moe-cache-mib","1024","-t","12"]
order=[.95,.93,.93,.95]
rates={}
with requests.Session() as session:
    session.trust_env=False
    for i,share in enumerate(order):
        label=f"{i}-{share:.2f}"
        with server(source,dest,label,fixed+["--moe-cache-cpu-share",str(share)],session):
            chat(session,URL,"Bonjour",False,24)
            samples={key:chat(session,URL,prompt,thinking,512)
                     for key,prompt,thinking in PROMPTS}
            rate=1024000/sum(sample["timings"]["predicted_ms"] for sample in samples.values())
            rates.setdefault(str(share),[]).append(rate)
            save(dest/(label+".json"),{"rate":rate,"gpu":gpu(),"samples":samples})
            print(label,round(rate,2),flush=True)
    save(dest/"summary.json",rates)


