"""Trace Nsight Systems du décodage sur le profil actuel du chat (port d'essai 8091).

Reprend la méthode de `profiler_qwen.py` (capture CUDA pendant une génération sans
raisonnement), avec la commande du chat en vigueur, puis exporte en SQLite et lance
`analyser_trace.py`.

    python scripts/profiler_gpu.py [--extra "flags"] [--nom suffixe]
"""
import argparse
from datetime import datetime, timezone
import json
import shlex
import subprocess
import sys
import time

import requests

import banc
from bench_chat import chat, PROMPTS
from campagne import ROOT, gpu, save

URL = "http://127.0.0.1:8091"
OT = r"blk\.(0|[2-9]|[1-3][0-9])\.ffn_(gate|up|down)_exps=CPU"


def command(model, extra):
    return [str(banc.SOURCE / "llama-cuda/llama-server.exe"), "-m", model, "--device", "CUDA0",
            "--fit", "off", "-ngl", "99", "-ot", OT, "-c", "73728", "-ctk", "q4_0", "-ctv", "q4_0",
            "-ub", "1024", "--lazy-mode", "on", "--cache-ram", "0", "--reasoning-budget", "2048",
            "--moe-cache-mib", "2048", "--moe-cache-cpu-share", "0.95", "-t", "12", "-fa", "on", "-np", "1",
            "--host", "127.0.0.1", "--port", "8091", *shlex.split(extra)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--modele", default="gsq3xxs", choices=banc.MODELS)
    parser.add_argument("--extra", default="")
    parser.add_argument("--nom", default="")
    parser.add_argument("--jetons", type=int, default=128)
    parser.add_argument("--prefill", type=int, default=0, help="capturer un prefill de N jetons au lieu du décodage")
    parser.add_argument("--binaire", default=None, help="dossier contenant llama-cuda/, relatif à ROOT")
    args = parser.parse_args()
    if args.binaire:
        banc.SOURCE = ROOT / args.binaire

    trace = ROOT / "results" / datetime.now(timezone.utc).strftime(f"trace-gpu{args.nom}-%Y%m%dT%H%M%SZ")
    trace.mkdir()
    nsys = next((ROOT / "downloads/nsight").glob("**/target-windows-x64/nsys.exe"))
    cmd = command(banc.MODELS[args.modele], args.extra)
    name = "Qwen" + trace.name[-16:]
    save(trace / "config.json", {"command": cmd, "cwd": str(banc.SOURCE), "gpu_before": gpu()})

    def cli(*a, timeout=600):
        v = subprocess.run([str(nsys), *a], cwd=banc.SOURCE, capture_output=True, timeout=timeout)
        with (trace / "nsight.log").open("a", encoding="utf-8") as log:
            log.write(str(a) + "\n" + (v.stdout + v.stderr).decode(errors="replace") + "\n")
        if v.returncode:
            raise RuntimeError((v.stdout + v.stderr).decode(errors="replace")[-2000:])

    s = requests.Session()
    s.trust_env = False
    log = (trace / "serveur.log").open("wb")
    launcher = subprocess.Popen([str(nsys), "launch", "--session-new=" + name, "--trace=cuda",
                                 "--cuda-graph-trace=node", *cmd], cwd=banc.SOURCE, stdout=log,
                                stderr=subprocess.STDOUT, creationflags=subprocess.CREATE_NO_WINDOW)
    try:
        for _ in range(300):
            if launcher.poll() not in (0, None):
                raise RuntimeError("échec du lancement Nsight")
            try:
                if s.get(URL + "/health", timeout=1).ok:
                    break
            except requests.RequestException:
                pass
            time.sleep(1)
        else:
            raise RuntimeError("serveur indisponible")
        chat(s, URL, "Bonjour", False, 24)

        def run(label):
            t0 = time.perf_counter()
            r = chat(s, URL, PROMPTS[1][1], False, args.jetons)
            save(trace / (label + ".json"), dict(r, elapsed_s=time.perf_counter() - t0, gpu=gpu()))
            print(label, round(r["timings"]["predicted_per_second"], 2), "jetons/s", flush=True)
        if args.prefill:
            cli("start", "--session=" + name, "--sample=none", "--cpuctxsw=none", "--output=" + str(trace / "decode"))
            data = banc.long_sample(s, args.prefill)
            cli("stop", "--session=" + name)
            print("prefill", data["timings"]["prompt_ms"], "ms", flush=True)
        else:
            run("chauffe")
            run("avant")
            cli("start", "--session=" + name, "--sample=none", "--cpuctxsw=none", "--output=" + str(trace / "decode"))
            run("capture")
            cli("stop", "--session=" + name)
            run("apres")
    finally:
        try:
            cli("shutdown", "--session=" + name, "--kill=true")
        finally:
            log.close()
    cli("export", "--type=sqlite", "--output=" + str(trace / "decode.sqlite"), str(trace / "decode.nsys-rep"))
    subprocess.run([sys.executable, str(ROOT / "scripts/analyser_trace.py"), str(trace / "decode.sqlite")], check=True)
    print(trace)


if __name__ == "__main__":
    main()
