"""Redémarre le chat Qwen4 si son unique slot est libre, puis vérifie son profil."""
from pathlib import Path
import subprocess
import time
import psutil
import requests

source=Path(r"C:\Users\andre\Documents\Codex\2026-12-04\https-github-com-nbald-llama-cpp")
url="http://127.0.0.1:8081"
with requests.Session() as session:
    session.trust_env=False
    status=session.get(url+"/slots",timeout=40).json()
    if any(slot["is_processing"] for slot in status):
        raise SystemExit("Le chat 35B traite une requête. Redémarrage annulé.")
    candidates=[]
    for process in psutil.process_iter(["name","cmdline"]):
        if process.info["name"]!="llama-server.exe":
            continue
        command=process.info["cmdline"] or []
        if "--port" in command and command[command.index("--port")+1]=="8081":
            candidates.append(process)
    if len(candidates)!=1:
        raise RuntimeError(f"Serveurs 35B sur 8081 trouvés: {len(candidates)}")
    old=candidates[0]
    old.terminate()
    old.wait(timeout=30)
    log=Path(__file__).resolve().parent.parent/"results/chat-35b-optimise.log"
    with log.open("wb") as output:
        launcher=subprocess.Popen(
            ["powershell.exe","-NoProfile","-ExecutionPolicy","Bypass","-File",
             str(source/"Start-Qwen.ps1"),"-Model","35B","-Backend","cuda",
             "-Port","8081"],
            cwd=source,stdout=output,stderr=subprocess.STDOUT,
            creationflags=subprocess.CREATE_NO_WINDOW,
        )
        for attempt in range(180):
            if launcher.poll() is not None:
                raise RuntimeError(f"Le lanceur s'est arrêté: {launcher.returncode}")
            try:
                health=session.get(url+"/health",timeout=2).json()
                if health.get("status")=="ok":
                    break
            except requests.RequestException:
                pass
            time.sleep(1)
        else:
            raise TimeoutError("Le chat n'a pas démarré")
    command=next(p.info["cmdline"] for p in psutil.process_iter(["name","cmdline"])
                 if p.info["name"]=="llama-server.exe"
                 and "--port" in (p.info["cmdline"] or [])
                 and p.info["cmdline"][p.info["cmdline"].index("--port")+1]=="8081")
    if command[command.index("-t")+1]!="12" or "--moe-cache-mib" not in command:
        raise RuntimeError("Profil optimisé absent")
    props=session.get(url+"/props",timeout=10).json()
    print("Chat prêt",props.get("build_info"),props["default_generation_settings"]["n_ctx"])
