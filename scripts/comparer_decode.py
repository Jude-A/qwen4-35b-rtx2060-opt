"""Balayage court à contexte identique. Un JSON et un journal par passage."""
import argparse
from datetime import datetime, timezone
from pathlib import Path
import time

import requests
import psutil
from campagne import MODEL, ROOT, URL, PROMPTS, chat, gpu, long_sample, pcie_samples, save, server


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("modele", choices=["Q4", "Q36", "4B"])
    parser.add_argument("--long", type=int, nargs="*", default=None, help="Préfixes réellement évalués sur le meilleur profil.")
    parser.add_argument("--temoin", action="store_true", help="Mesure uniquement le profil de référence.")
    args = parser.parse_args()
    directory = ROOT/"results"/datetime.now(timezone.utc).strftime("decode-%Y%m%dT%H%M%SZ")
    directory.mkdir()
    specs = []
    if args.modele == "4B":
        model = "models/Qwen3.5-4B-Q4_K_M.gguf"
        specs = [("4B", ["--fit","off","-ngl","99"])]
    else:
        model = MODEL if args.modele == "Q4" else str(ROOT/"models/Qwen3.6-35B-A3B-UD-IQ3_S.gguf")
        trials = ([(36,1024,8),(36,1024,4),(36,1024,6),(36,1024,12),(38,1536,8),(36,1024,8)]
                  if args.modele == "Q4" else [(36,768,8),(34,768,8),(36,1024,8),(38,1536,8)])
        for i, (layers,cache,threads) in enumerate(trials):
            specs.append((f"{args.modele}-{i}-l{layers}-m{cache}-t{threads}",
                          ["--fit","off","-ngl","99","-ncmoe",str(layers),"--moe-cache-mib",str(cache),
                           "--moe-cache-cpu-share","0.95","-t",str(threads)]))
        if args.modele == "Q36":
            specs.append(("Q36-fit", ["--fit","on","-fitc","73728","-fitt","512"]))
    if args.temoin:
        specs = specs[:1]
    with requests.Session() as session:
        session.trust_env = False
        scores = []
        for label, flags in specs:
            with server(args.source,directory,label,flags,session,model=model) as proc:
                chat(session,URL,"Explique en deux phrases ce qu'est une sauvegarde.",False,24)
                process = psutil.Process(proc.pid)
                def cpu_s():
                    times = process.cpu_times()
                    return times.user + times.system
                start = time.monotonic()
                cpu_start = cpu_s()
                with pcie_samples(directory/f"{label}-pcie.json"):
                    samples = {k:chat(session,URL,p,t,160) for k,p,t in PROMPTS}
                cpu = (cpu_s()-cpu_start)/(time.monotonic()-start)
                rate = sum(s["usage"]["completion_tokens"] for s in samples.values())*1000/sum(
                    s["timings"]["predicted_ms"] for s in samples.values())
                save(directory/f"{label}.json", {"rate":rate,"samples":samples,
                     "cpu_seconds_per_wall_second":cpu,"gpu":gpu()})
                scores.append((rate, label, flags))
                print(label, round(rate,2), round(cpu,2), flush=True)
        lengths = args.long if args.long is not None else ([8192, 32768] if args.modele == "4B" else [])
        if lengths:
            _, label, flags = max(scores, key=lambda row: row[0])
            with server(args.source,directory,label+"-long",flags,session,model=model):
                chat(session,URL,"Explique en deux phrases ce qu'est une sauvegarde.",False,24)
                for n in lengths:
                    result = long_sample(session, n, follow_up=True)
                    save(directory/f"{label}-long-{n}.json", result)
                    print(label, n, result["recall_in_first_100_chars"],
                          round(result["timings"]["predicted_per_second"],2), flush=True)


if __name__ == "__main__":
    main()


