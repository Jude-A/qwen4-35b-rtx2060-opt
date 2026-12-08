"""Capture Nsight d'un binaire A/B pour vérifier les noyaux fusionnés."""
import argparse
from datetime import datetime, timezone
import json
import socket
import subprocess
import time

import requests

from bench_chat import PROMPTS, chat
from campagne import ROOT, URL, gpu, save


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variant", choices=["temoin", "fusion"])
    args = parser.parse_args()
    trace = ROOT / "results" / datetime.now(timezone.utc).strftime(f"fusion-trace-{args.variant}-%Y%m%dT%H%M%SZ")
    trace.mkdir()
    nsys = next((ROOT / "downloads/nsight").glob("**/target-windows-x64/nsys.exe"))
    source = ROOT / "downloads" / f"ab-{args.variant}"
    model_root = ROOT.parent.parent / "Codex/2026-12-04/https-github-com-nbald-llama-cpp"
    model = model_root / "models/UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf"
    command = [str(source / "llama-cuda/llama-server.exe"), "-m", str(model), "--device", "CUDA0",
               "-c", "73728", "-ctk", "q8_0", "-ctv", "q8_0", "-ub", "256",
               "--lazy-mode", "on", "--cache-ram", "0", "--reasoning-budget", "2048",
               "-t", "12", "-np", "1", "-fa", "on", "--port", "8091", "--host", "127.0.0.1",
               "-lv", "4", "--fit", "off", "-ngl", "99", "-ncmoe", "36",
               "--moe-cache-mib", "1024", "--moe-cache-cpu-share", "0.95"]
    save(trace / "command.json", {"cwd": str(source), "command": command, "gpu_before": gpu()})
    name = f"Fusion{args.variant}{int(time.time())}"

    def control(*parts):
        result = subprocess.run([str(nsys), *parts], cwd=source, capture_output=True, timeout=180)
        with (trace / "nsight.log").open("ab") as log:
            log.write(result.stdout + result.stderr)
        if result.returncode:
            raise RuntimeError((result.stdout + result.stderr).decode(errors="replace")[-1000:])

    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 8091))
    with (trace / "server.log").open("wb") as log:
        launcher = subprocess.Popen([str(nsys), "launch", "--session-new=" + name,
                                     "--trace=cuda", "--cuda-graph-trace=node", *command],
                                    cwd=source, stdout=log, stderr=subprocess.STDOUT,
                                    creationflags=subprocess.CREATE_NO_WINDOW)
        try:
            with requests.Session() as session:
                session.trust_env = False
                for _ in range(120):
                    if launcher.poll() not in (0, None):
                        raise RuntimeError(f"Nsight launch exited {launcher.returncode}")
                    try:
                        if session.get(URL + "/health", timeout=2).ok:
                            break
                    except requests.RequestException:
                        pass
                    time.sleep(1)
                else:
                    raise TimeoutError("test server did not start")
                for _ in range(3):
                    chat(session, URL, PROMPTS[1][1], False, 96)
                control("start", "--session=" + name, "--sample=none", "--cpuctxsw=none",
                        "--output=" + str(trace / "decode"))
                sample = chat(session, URL, PROMPTS[1][1], False, 96)
                save(trace / "capture.json", sample)
                control("stop", "--session=" + name)
        finally:
            try:
                control("shutdown", "--session=" + name, "--kill=true")
            finally:
                if launcher.poll() is None:
                    launcher.wait(timeout=30)
    print(trace)


if __name__ == "__main__":
    main()
