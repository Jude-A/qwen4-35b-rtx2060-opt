"""A/B de deux compilations CUDA du même commit, avec sorties gloutonnes."""
import argparse
from datetime import datetime, timezone
import shutil

import requests

from bench_chat import PROMPTS
from campagne import ROOT, URL, gpu, save, server


MODEL_ROOT = ROOT.parent.parent / "Codex/2026-12-04/https-github-com-nbald-llama-cpp"
MODEL = MODEL_ROOT / "models/UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf"


def stage(name):
    built = ROOT / "llama-baseline/build-cuda-vs2022/bin"
    target = ROOT / "downloads" / f"ab-{name}" / "llama-cuda"
    target.mkdir(parents=True, exist_ok=True)
    for file in built.iterdir():
        if file.is_file() and file.suffix.lower() in (".dll", ".exe"):
            shutil.copy2(file, target / file.name)
    cuda_bin = ROOT / "downloads/cuda-13/bin/x64"
    for file in cuda_bin.glob("*.dll"):
        shutil.copy2(file, target / file.name)
    if not (target / "llama-server.exe").exists():
        raise FileNotFoundError(target / "llama-server.exe")
    return target.parent


def request(session, prompt, thinking, tokens):
    response = session.post(URL + "/v1/chat/completions", json={
        "messages": [{"role": "user", "content": prompt}],
        "chat_template_kwargs": {"enable_thinking": thinking},
        "temperature": 0.0, "seed": 42, "max_tokens": tokens,
        "ignore_eos": True, "cache_prompt": False,
    }, timeout=360)
    response.raise_for_status()
    data = response.json()
    return {"usage": data["usage"], "timings": data["timings"],
            "content": data["choices"][0]["message"]["content"],
            "reasoning_content": data["choices"][0]["message"].get("reasoning_content")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["temoin", "fusion"])
    parser.add_argument("--smoke", choices=["temoin", "fusion"])
    args = parser.parse_args()
    if args.stage:
        print(stage(args.stage))
        return
    roots = {name: ROOT / "downloads" / f"ab-{name}" for name in ("temoin", "fusion")}
    if args.smoke:
        directory = ROOT / "results" / datetime.now(timezone.utc).strftime("fusion-smoke-%Y%m%dT%H%M%SZ")
        directory.mkdir()
        with requests.Session() as session:
            session.trust_env = False
            with server(roots[args.smoke], directory, args.smoke, ["--fit", "off", "-ngl", "99",
                                                               "-ncmoe", "36", "--moe-cache-mib", "1024",
                                                               "--moe-cache-cpu-share", "0.95", "-t", "12"],
                        session, model=str(MODEL)):
                result = request(session, "Explique une sauvegarde en une phrase.", False, 24)
        print(result["timings"]["predicted_per_second"], result["content"])
        print(directory)
        return
    directory = ROOT / "results" / datetime.now(timezone.utc).strftime("fusion-ab-%Y%m%dT%H%M%SZ")
    directory.mkdir()
    flags = ["--fit", "off", "-ngl", "99", "-ncmoe", "36", "--moe-cache-mib", "1024",
             "--moe-cache-cpu-share", "0.95", "-t", "12"]
    all_runs = []
    for i, name in enumerate(("temoin", "fusion", "fusion", "temoin")):
        label = f"{i}-{name}"
        with requests.Session() as session:
            session.trust_env = False
            with server(roots[name], directory, label, flags, session, model=str(MODEL)):
                request(session, "Explique en deux phrases ce qu'est une sauvegarde.", False, 24)
                samples = {key: request(session, prompt, thinking, 512)
                           for key, prompt, thinking in PROMPTS}
                vram = gpu()
        tokens = sum(x["usage"]["completion_tokens"] for x in samples.values())
        seconds = sum(x["timings"]["predicted_ms"] for x in samples.values()) / 1000
        row = {"label": label, "rate": tokens / seconds, "vram": vram, "samples": samples}
        save(directory / f"{label}.json", row)
        all_runs.append(row)
        print(label, round(row["rate"], 2), vram, flush=True)
    for key, _, _ in PROMPTS:
        outputs = {(r["samples"][key]["content"], r["samples"][key]["reasoning_content"])
                   for r in all_runs}
        print(key, "identical" if len(outputs) == 1 else "DIFFERENT", flush=True)
    print(directory)


if __name__ == "__main__":
    main()
