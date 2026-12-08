"""Campagne locale CUDA. Les deux serveurs de chat peuvent rester en veille."""
import argparse
from contextlib import contextmanager
import ctypes as ct
from datetime import datetime, timezone
import json
from pathlib import Path
import socket
import statistics
import subprocess
import threading
import time

import requests
from bench_chat import PROMPTS, chat

URL = "http://127.0.0.1:8091"
ROOT = Path(__file__).resolve().parent.parent
MODEL = "models/UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf"


def gpu():
    line = subprocess.check_output([
        "nvidia-smi", "--query-gpu=memory.free,temperature.gpu",
        "--format=csv,noheader,nounits"], text=True).splitlines()[0]
    free, temp = map(int, line.split(","))
    return {"free_mib": free, "temperature_c": temp}


def save(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


@contextmanager
def server(src, directory, label, flags, session, model=MODEL):
    deadline = time.monotonic() + 660
    while gpu()["free_mib"] < 4800:
        if time.monotonic() >= deadline:
            raise RuntimeError("VRAM occupée par une autre application pendant 11 minutes")
        time.sleep(5)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 8091))
    command = [str(src / "llama-cuda/llama-server.exe"), "-m", model, "--device", "CUDA0",
               "-c", "73728", "-ctk", "q8_0", "-ctv", "q8_0", "-ub", "256",
               "--lazy-mode", "on", "--cache-ram", "0", "--reasoning-budget", "2048",
               "-t", "8", "-np", "1", "-fa", "on", "--port", "8091", "--host",
               "127.0.0.1", "-lv", "4", *flags]
    save(directory / f"{label}-command.json", {"cwd": str(src), "command": command, "gpu": gpu()})
    with (directory / f"{label}.log").open("wb") as log:
        proc = subprocess.Popen(command, cwd=src, stdout=log, stderr=subprocess.STDOUT,
                                creationflags=subprocess.CREATE_NO_WINDOW)
        try:
            for _ in range(180):
                if proc.poll() is not None:
                    raise RuntimeError(f"{label}: arrêt {proc.returncode}")
                try:
                    if session.get(URL + "/health", timeout=2).ok:
                        break
                except requests.RequestException:
                    pass
                time.sleep(1)
            else:
                raise TimeoutError(label)
            yield proc
        finally:
            if proc.poll() is None:
                proc.terminate()
            proc.wait(timeout=30)


@contextmanager
def pcie_samples(path):
    """Compteurs PCIe globaux NVML par demi-seconde, dans le sens vu du GPU."""
    nvml = ct.CDLL("nvml.dll")
    if nvml.nvmlInit_v2() != 0:
        raise RuntimeError("Initialisation NVML impossible")
    samples = []
    try:
        device = ct.c_void_p()
        if nvml.nvmlDeviceGetHandleByIndex_v2(0, ct.byref(device)) != 0:
            raise RuntimeError("GPU 0 indisponible")
        stop = threading.Event()
        start = time.monotonic()

        def sample():
            while not stop.is_set():
                row = {"elapsed_s": time.monotonic() - start}
                for index, field in enumerate(("tx_KB_s", "rx_KB_s")):
                    value = ct.c_uint()
                    rc = nvml.nvmlDeviceGetPcieThroughput(device, index, ct.byref(value))
                    row[field] = value.value if rc == 0 else None
                samples.append(row)
                stop.wait(0.5)

        worker = threading.Thread(target=sample)
        worker.start()
        try:
            yield
        finally:
            stop.set()
            worker.join()
            save(path, samples)
    finally:
        nvml.nvmlShutdown()



def post(session, endpoint, payload):
    reply = session.post(URL + endpoint, json=payload, timeout=3600)
    reply.raise_for_status()
    return reply.json()


def long_sample(session, length, follow_up=False):
    def tokenize(text):
        return post(session, "/tokenize", {"content": text, "add_special": False,
                                           "parse_special": True})["tokens"]

    marker = "DOCUMENT_ICI"
    question = ("Voici le registre. " + marker +
                "\nQuel est le code de contrôle ? Commence par le code exact puis explique.")
    template = post(session, "/apply-template", {"messages": [{"role": "user", "content": question}],
                    "chat_template_kwargs": {"enable_thinking": False}})["prompt"]
    before, after = template.split(marker)
    head = tokenize(before + "\nLe code de contrôle est SILEX-4827.\n")
    tail = tokenize(after)
    rows = "".join(f"Ligne {i:04d} : dossier de maintenance classé au registre.\n"
                   for i in range(7000))
    ids = head + tokenize(rows)[:length-len(head)-len(tail)] + tail
    assert len(ids) == length
    answer = post(session, "/completion", {"prompt": ids, "n_predict": 512,
                  "temperature": 0, "seed": 42, "cache_prompt": False, "ignore_eos": True})
    result = {"input_tokens": length, "recall_in_first_100_chars": "SILEX-4827" in answer["content"][:100],
            "content": answer["content"], "timings": answer["timings"],
            "tokens_evaluated": answer.get("tokens_evaluated"), "truncated": answer.get("truncated")}


    if follow_up:
        history = [{"role": "user", "content": question},
                   {"role": "assistant", "content": answer["content"].split("\n\n")[0]},
                   {"role": "user", "content": "Rappelle le code en une ligne."}]
        continuation = post(session, "/apply-template", {"messages": history,
                            "chat_template_kwargs": {"enable_thinking": False}})["prompt"]
        next_head, next_tail = continuation.split(marker)
        if next_head != before:
            raise ValueError("Le préfixe du template a changé")
        next_ids = ids[:len(ids)-len(tail)] + tokenize(next_tail)
        second = post(session, "/completion", {"prompt": next_ids, "n_predict": 32,
                      "temperature": 0, "seed": 42, "cache_prompt": True})
        result["follow_up"] = {"input_tokens": len(next_ids), "timings": second["timings"],
                               "content": second["content"], "truncated": second.get("truncated")}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--cpu-layers", type=int, default=32)
    parser.add_argument("--long", type=int, nargs="*", default=[8192, 32768, 65536])
    parser.add_argument("--check", choices=["fit", "fixe", "cache256", "cache512",
                                            "cache512-share50", "cache512-share95", "cache1024-share95", "poll0"],
                        help="Mesure une variante et ses préfixes sans refaire le tri.")
    parser.add_argument("--finalistes", action="store_true", help="Compare les caches avec calcul CPU des absences.")
    args = parser.parse_args()
    directory = ROOT / "results" / datetime.now(timezone.utc).strftime("campagne-%Y%m%dT%H%M%SZ")
    directory.mkdir()
    fit = ["--fit", "on", "-fitc", "73728", "-fitt", "512"]
    fixed = ["--fit", "off", "-ngl", "99", "-ncmoe", str(args.cpu_layers)]
    cases = {"fit": fit, "fixe": fixed, "cache256": fixed + ["--moe-cache-mib", "256"],
             "cache512": fixed + ["--moe-cache-mib", "512"],
             "poll0": fit + ["--poll", "0"]}
    rates = {name: [] for name in cases}
    with requests.Session() as session:
        session.trust_env = False

        def run(name, label, lengths=(), tokens=160):
            print(label, flush=True)
            with server(args.source, directory, label, cases[name], session):
                chat(session, URL, "Explique en deux phrases ce qu'est une sauvegarde.", False, 24)
                with pcie_samples(directory / f"{label}-pcie.json"):
                    samples = {k: chat(session, URL, p, t, tokens) for k, p, t in PROMPTS}
                rate = sum(s["usage"]["completion_tokens"] for s in samples.values()) * 1000 / sum(
                    s["timings"]["predicted_ms"] for s in samples.values())
                rates[name].append(rate)
                save(directory / f"{label}.json", {"rate": rate, "samples": samples, "gpu": gpu()})
                print(label, round(rate, 2), flush=True)
                for n in lengths:
                    data = long_sample(session, n, follow_up=bool(args.check))
                    save(directory / f"{label}-{n}.json", data)
                    print(n, data["timings"], flush=True)

        if args.finalistes:
            for size, share in ((512, 95), (768, 95), (1024, 95), (512, 100)):
                name = f"cache{size}-share{share}"
                cases[name] = fixed + ["--moe-cache-mib", str(size),
                                       "--moe-cache-cpu-share", str(share / 100)]
                rates[name] = []
                run(name, "tri-" + name)
            best = max((key for key, values in rates.items() if values), key=lambda k: rates[k][0])
            rates["fit"] = []
            for name in ("fit", best, best, "fit", "fit", best):
                run(name, f"ab{len(rates[name])}-{name}")
            save(directory / "synthese.json", {"rates": rates, "candidate": best})
            run("fit", "sortie512-fit", tokens=512)
            run(best, "sortie512-" + best, args.long, tokens=512)
            return
        if args.check:
            if "-share" in args.check:
                share = int(args.check.split("share")[1]) / 100
                size = args.check.split("-")[0].removeprefix("cache")
                cases[args.check] = fixed + ["--moe-cache-mib", size, "--moe-cache-cpu-share", str(share)]
                rates[args.check] = []
            run(args.check, "controle-" + args.check, args.long)
            return
        for name in cases:
            run(name, "tri-" + name)
        challenger = max((key for key in rates if key != "fit"), key=lambda k: rates[k][0])
        for name in (challenger, "fit", "fit", challenger):
            run(name, f"rep{len(rates[name])+1}-{name}")
        winner = max(("fit", challenger), key=lambda k: statistics.median(rates[k]))
        save(directory / "synthese.json", {"short_rates": rates, "winner_by_median": winner})
        run(winner, "long-" + winner, args.long)


if __name__ == "__main__":
    main()







