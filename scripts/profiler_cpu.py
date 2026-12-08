import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import time
from datetime import datetime, timezone
import psutil
import requests
from campagne import ROOT, URL, save, server
from bench_chat import chat, PROMPTS

dest=ROOT/"results"/datetime.now(timezone.utc).strftime("cpu-%Y%m%dT%H%M%SZ")
dest.mkdir()
ref=json.loads((ROOT/"results/campagne-20261205T002417Z/ab1-cache1024-share95-command.json").read_text())
sleepy=ROOT/"downloads/verysleepy/unpack/app/sleepy.exe"
s=requests.Session()
s.trust_env=False
with server(Path(ref["cwd"]),dest,"cpu",ref["command"][ref["command"].index("--fit"): ],s) as proc:
    # Toutes les options de placement du témoin sont en fin de commande.
    run=lambda count:chat(s,URL,PROMPTS[1][1],False,count)
    run(96)
    for i in range(2):
        save(dest/f"temoin{i}.json",run(96))
    process=psutil.Process(proc.pid)
    with ThreadPoolExecutor(1) as pool:
        future=pool.submit(run,512)
        # Attendre le décodage avant de sélectionner les threads actifs.
        for _ in range(120):
            with requests.Session() as obs:
                obs.trust_env=False
                slot=obs.get(URL+"/slots",timeout=3).json()[0]
            nxt=slot.get("next_token",[])
            if isinstance(nxt, list): nxt=nxt[0] if nxt else {}
            if slot.get("is_processing") and nxt.get("n_decoded",0)>=24:break
            time.sleep(.15)
        else: raise RuntimeError("Décodage non détecté")
        def threads():
            return {t.id:t.user_time+t.system_time for t in process.threads()}
        a=threads()
        time.sleep(1)
        b=threads()
        active=sorted(((b[t]-a[t],t) for t in a.keys() & b.keys() if b[t]>a[t]),reverse=True)
        save(dest/"threads.json",active)
        # La version 0.91 échantillonne tous les threads du processus.
        capture=subprocess.Popen([sleepy,"-q","-a",str(proc.pid),"-t","5",
                                   "-o",str(dest/"decode.sleepy")],creationflags=subprocess.CREATE_NO_WINDOW)
        try:
            save(dest/"capture.json",future.result())
            capture.wait(timeout=45)
            if not (dest/"decode.sleepy").exists():raise RuntimeError("Profil CPU absent")
        finally:
            if capture.poll() is None:capture.terminate()
    save(dest/"apres.json",run(96))
print(dest)


