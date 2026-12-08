"""Run an isolated server with the instrumented CPU backend."""
from datetime import datetime, timezone
import json
import os
import shutil
import subprocess
import time

import requests

from bench_chat import PROMPTS, chat
from campagne import ROOT, gpu


def main():
    model_root = ROOT.parent.parent / "Codex/2026-12-04/https-github-com-nbald-llama-cpp"
    runtime_dir = ROOT / "downloads/profile-runtime"
    runtime_dir.mkdir(parents=True, exist_ok=True)
    for source in (model_root / "llama-cuda").iterdir():
        if source.is_file() and not source.name.startswith("ggml-cpu-"):
            target_file = runtime_dir / source.name
            if not target_file.exists():
                os.link(source, target_file)
    shutil.copy2(ROOT / "llama-src/build-profile-dl/bin/ggml-cpu.dll",
                 runtime_dir / "ggml-cpu-haswell.dll")
    runtime = runtime_dir / "llama-server.exe"
    target = ROOT / "results" / datetime.now(timezone.utc).strftime("experts-%Y%m%dT%H%M%SZ")
    target.mkdir()
    command = [str(runtime), "-m", "models/UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf",
               "--device", "CUDA0", "-c", "73728", "-ctk", "q8_0", "-ctv", "q8_0", "-ub", "256",
               "--lazy-mode", "on", "--cache-ram", "0", "--reasoning-budget", "2048",
               "-t", "12", "-np", "1", "-fa", "on", "--port", "8091", "--host", "127.0.0.1",
               "--fit", "off", "-ngl", "99", "-ncmoe", "36", "--moe-cache-mib", "1024",
               "--moe-cache-cpu-share", "0.95", "-lv", "3"]
    (target / "command.json").write_text(json.dumps(command, indent=2))
    with (target / "server.log").open("wb") as log:
        proc = subprocess.Popen(command, cwd=model_root, stdout=log, stderr=subprocess.STDOUT,
                                creationflags=subprocess.CREATE_NO_WINDOW)
        try:
            with requests.Session() as session:
                session.trust_env = False
                for _ in range(180):
                    if proc.poll() is not None:
                        raise RuntimeError(f"server exited {proc.returncode}")
                    try:
                        if session.get("http://127.0.0.1:8091/health", timeout=2).ok:
                            break
                    except requests.RequestException:
                        pass
                    time.sleep(1)
                else:
                    raise TimeoutError("server did not start")
                chat(session, "http://127.0.0.1:8091", "Explique une sauvegarde.", False, 24)
                for name, prompt, thinking in PROMPTS:
                    result = chat(session, "http://127.0.0.1:8091", prompt, thinking, 160)
                    (target / f"{name}.json").write_text(json.dumps(result, indent=2))
                    print(name, result["timings"]["predicted_per_second"], gpu(), flush=True)
        finally:
            if proc.poll() is None:
                proc.terminate()
            proc.wait(timeout=30)
    print(target)


if __name__ == "__main__":
    main()
