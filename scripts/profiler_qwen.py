"""Profile le serveur local de référence avec Nsight Systems pour Windows."""
from datetime import datetime, timezone
import json
from pathlib import Path
import socket
import subprocess
import time

import requests
import psutil
from campagne import ROOT, URL, gpu, save
from bench_chat import chat, PROMPTS

trace = ROOT/"results"/datetime.now(timezone.utc).strftime("profil-%Y%m%dT%H%M%SZ")
trace.mkdir()
nsys = next((ROOT/"downloads/nsight").glob("**/target-windows-x64/nsys.exe"))
config = json.loads((ROOT/"results/campagne-20261205T002417Z/ab1-cache1024-share95-command.json").read_text())
cmd = config["command"]
name = "Qwen"+trace.name[7:]
with socket.socket() as sock:
    sock.bind(("127.0.0.1",8091))
def cli(*args):
    with (trace/"nsight.log").open("a",encoding="utf-8") as log:
        v=subprocess.run([nsys,*args],cwd=config["cwd"],capture_output=True,timeout=180)
        log.write(str(args)+"\n"+(v.stdout+v.stderr).decode(errors="replace")+"\n")
        if v.returncode:
            raise RuntimeError((v.stdout+v.stderr).decode(errors="replace"))
save(trace/"config.json",dict(config,gpu_before=gpu()))
s=requests.Session()
s.trust_env=False
log=(trace/"serveur.log").open("wb")
launcher=subprocess.Popen([nsys,"launch","--session-new="+name,"--trace=cuda","--cuda-graph-trace=node",*cmd],
                          cwd=config["cwd"],stdout=log,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW)
try:
    for _ in range(120):
        if launcher.poll() not in (0,None):
            raise RuntimeError("Échec du lancement Nsight")
        try:
            if s.get(URL+"/health",timeout=1).ok:break
        except requests.ConnectionError:pass
        time.sleep(1)
    else:raise RuntimeError("Serveur indisponible")
    process=next(p for p in psutil.process_iter(["name","cmdline"]) if p.info["name"]=="llama-server.exe" and "8091" in (p.info["cmdline"] or []))
    chat(s,URL,"Bonjour",False,24)
    def run(label):
        a=process.cpu_times()
        start=time.perf_counter()
        result=chat(s,URL,PROMPTS[1][1],False,96)
        b=process.cpu_times()
        save(trace/(label+".json"),dict(result,elapsed_s=time.perf_counter()-start,
             process_cpu_s=b.user+b.system-a.user-a.system,gpu=gpu()))
    run("chauffe")
    run("stabilisation")
    run("avant")
    cli("start","--session="+name,"--sample=none","--cpuctxsw=none","--output="+str(trace/"decode"))
    run("capture")
    cli("stop","--session="+name)
    run("apres")
finally:
    try:cli("shutdown","--session="+name,"--kill=true")
    finally:log.close()
print(trace,flush=True)


