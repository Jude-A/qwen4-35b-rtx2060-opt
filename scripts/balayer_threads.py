"""Balayage court du décodage avec placement et cache fixes."""
from datetime import datetime, timezone
from pathlib import Path
import json
import statistics
import time

import psutil
import requests

from bench_chat import PROMPTS, chat
from campagne import ROOT, URL, gpu, save, server

source=Path(r"C:\Users\andre\Documents\Codex\2026-12-04\https-github-com-nbald-llama-cpp")
dest=ROOT/"results"/datetime.now(timezone.utc).strftime("threads-%Y%m%dT%H%M%SZ")
dest.mkdir()
fixed=["--fit","off","-ngl","99","-ncmoe","36","--moe-cache-mib","1024","--moe-cache-cpu-share","0.95"]
cases=[("t8",["-t","8"]),("t12",["-t","12"]),("t16",["-t","16"]),
       ("t8poll0",["-t","8","--poll","0"]),("t10",["-t","10"]),
       ("t8rep",["-t","8"])]
with requests.Session() as session:
    session.trust_env=False
    for name,flags in cases:
        with server(source,dest,name,fixed+flags,session) as proc:
            chat(session,URL,"Bonjour",False,24)
            process=psutil.Process(proc.pid)
            startcpu=sum(process.cpu_times()[:2])
            start=time.perf_counter()
            samples={label:chat(session,URL,prompt,thinking,160)
                     for label,prompt,thinking in PROMPTS}
            elapsed=time.perf_counter()-start
            cpu=sum(process.cpu_times()[:2])-startcpu
            rate=320000/sum(sample["timings"]["predicted_ms"] for sample in samples.values())
            save(dest/(name+".json"),{"rate":rate,"cpu_cores":cpu/elapsed,
                 "gpu":gpu(),"samples":samples})
            print(name,round(rate,2),round(cpu/elapsed,2),flush=True)
