"""Compare placement MoE et cache GPU sous une charge de décodage identique."""
from datetime import datetime, timezone
import json

import requests

from bench_chat import PROMPTS, chat
from campagne import ROOT, URL, gpu, save, server


def main():
    source = ROOT.parent.parent / "Codex/2026-12-04/https-github-com-nbald-llama-cpp"
    directory = ROOT / "results" / datetime.now(timezone.utc).strftime("placement-cache-%Y%m%dT%H%M%SZ")
    directory.mkdir()
    cases = [(36, 1024), (38, 768), (40, 512), (36, 768), (38, 1024), (36, 1024)]
    with requests.Session() as session:
        session.trust_env = False
        for i, (layers, cache) in enumerate(cases):
            label = f"{i}-l{layers}-m{cache}"
            flags = ["--fit", "off", "-ngl", "99", "-ncmoe", str(layers),
                     "--moe-cache-mib", str(cache), "--moe-cache-cpu-share", "0.95", "-t", "12"]
            with server(source, directory, label, flags, session):
                chat(session, URL, "Explique en deux phrases ce qu'est une sauvegarde.", False, 24)
                samples = {name: chat(session, URL, prompt, thinking, 160)
                           for name, prompt, thinking in PROMPTS}
                vram = gpu()
            rate = sum(x["usage"]["completion_tokens"] for x in samples.values()) * 1000 / sum(
                x["timings"]["predicted_ms"] for x in samples.values())
            save(directory / f"{label}.json", {"rate": rate, "vram": vram, "samples": samples})
            print(label, round(rate, 2), vram, flush=True)
    print(directory)


if __name__ == "__main__":
    main()
