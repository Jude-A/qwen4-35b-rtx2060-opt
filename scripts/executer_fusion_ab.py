"""Libère temporairement la RTX, exécute l'A/B, puis restaure les chats."""
from pathlib import Path
import subprocess
import time

import psutil
import requests

from campagne import ROOT, gpu


SOURCE = ROOT.parent.parent / "Codex/2026-12-04/https-github-com-nbald-llama-cpp"


def find_server(port):
    matches = []
    for process in psutil.process_iter(["name", "cmdline"]):
        if process.info["name"] != "llama-server.exe":
            continue
        command = process.info["cmdline"] or []
        if "--port" in command and command[command.index("--port") + 1] == str(port):
            matches.append(process)
    if len(matches) != 1:
        raise RuntimeError(f"Expected one server on {port}, found {len(matches)}")
    return matches[0]


def stop_idle(session, port):
    slots = session.get(f"http://127.0.0.1:{port}/slots", timeout=20).json()
    if any(slot["is_processing"] for slot in slots):
        raise RuntimeError(f"Chat {port} is processing a request")
    process = find_server(port)
    process.terminate()
    process.wait(timeout=30)
    print("paused", port, flush=True)


def wait_gpu_free(minimum, seconds):
    deadline = time.monotonic() + seconds
    while gpu()["free_mib"] < minimum:
        if time.monotonic() >= deadline:
            raise TimeoutError(f"RTX still has less than {minimum} MiB free")
        time.sleep(5)


def restart(session, port, model):
    log_path = ROOT / "results" / f"fusion-restore-{port}.log"
    with log_path.open("wb") as log:
        launcher = subprocess.Popen(
            ["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File",
             str(SOURCE / "Start-Qwen.ps1"), "-Model", model, "-Backend", "cuda", "-Port", str(port)],
            cwd=SOURCE, stdout=log, stderr=subprocess.STDOUT,
            creationflags=subprocess.CREATE_NO_WINDOW,
        )
    for _ in range(180):
        if launcher.poll() is not None:
            raise RuntimeError(f"Chat {port} restart exited {launcher.returncode}; see {log_path}")
        try:
            response = session.get(f"http://127.0.0.1:{port}/health", timeout=2)
            if response.ok and response.json().get("status") == "ok":
                print("restored", port, flush=True)
                return
        except requests.RequestException:
            pass
        time.sleep(1)
    raise TimeoutError(f"Chat {port} did not become ready; see {log_path}")


def main():
    stopped = []
    with requests.Session() as session:
        session.trust_env = False
        try:
            stop_idle(session, 8081)
            stopped.append((8081, "35B"))
            time.sleep(5)
            if gpu()["free_mib"] < 4800:
                stop_idle(session, 8080)
                stopped.append((8080, "4B"))
            wait_gpu_free(4800, 120)
            for args in (("--smoke", "temoin"), ("--smoke", "fusion"), ()):
                subprocess.run(["python", str(ROOT / "scripts/comparer_fusion.py"), *args],
                               cwd=ROOT, check=True)
        finally:
            # Restore the 35B chat first; the 4B chat waits for its idle sleep.
            if (8081, "35B") in stopped:
                restart(session, 8081, "35B")
            if (8080, "4B") in stopped:
                wait_gpu_free(4800, 660)
                restart(session, 8080, "4B")


if __name__ == "__main__":
    main()
