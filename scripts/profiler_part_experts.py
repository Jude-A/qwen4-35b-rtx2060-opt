"""Phase 3a, étape 1 : part du temps par jeton passée dans les experts CPU.

Lance le serveur avec le backend CPU instrumenté (`GGML_MOE_PROFILE`, chronométrage du thread 0
par nœud), sur le profil du chat (GSQ-RCO IQ3_XXS), génère une longue réponse puis analyse les
rapports `ggml_wall_profile` émis pendant la génération. Les écarts entre rapports consécutifs
donnent, sur une même fenêtre d'horloge, le temps du graphe CPU et de chaque opération.

    python scripts/profiler_part_experts.py [--modele gsq3xxs]
"""
import argparse
from datetime import datetime, timezone
import json
import os
import re
import shutil
import subprocess
import time

import requests

import banc
from bench_chat import chat
from campagne import ROOT, gpu

URL = "http://127.0.0.1:8091"
PROMPT = ("Écris un guide détaillé, en plusieurs sections numérotées, sur la sauvegarde des données "
          "d'un petit cabinet comptable : risques, règle 3-2-1, choix du matériel, chiffrement, tests de "
          "restauration, procédures écrites et erreurs fréquentes. Développe chaque section.")


def parse(log_text):
    rows = []
    for line in log_text.splitlines():
        if "ggml_wall_profile" not in line:
            continue
        row = {k: int(v) for k, v in re.findall(r"(\S+?)=(\d+)", line)}
        rows.append(row)
    return rows


def windows(rows):
    out = []
    for a, b in zip(rows, rows[1:]):
        d = {k: b.get(k, 0) - a.get(k, 0) for k in b}
        if d["now_us"] <= 0:
            continue
        out.append(d)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--modele", default="gsq3xxs", choices=banc.MODELS)
    parser.add_argument("--ncmoe", default="37")
    parser.add_argument("--jetons", type=int, default=1024)
    parser.add_argument("--extra", default="", help="flags ajoutés tels quels (séparés par des espaces)")
    parser.add_argument("--nom", default="")
    args = parser.parse_args()

    model_root = banc.SOURCE
    runtime_dir = ROOT / "downloads/profile-runtime"
    for source in (model_root / "llama-cuda").iterdir():
        if source.is_file() and not source.name.startswith("ggml-cpu-"):
            target_file = runtime_dir / source.name
            if not target_file.exists():
                os.link(source, target_file)
    shutil.copy2(ROOT / "llama-src/build-profile-dl/bin/ggml-cpu.dll", runtime_dir / "ggml-cpu-haswell.dll")
    target = ROOT / "results" / datetime.now(timezone.utc).strftime(f"part-experts-{args.modele}{args.nom}-%Y%m%dT%H%M%SZ")
    target.mkdir()
    command = [str(runtime_dir / "llama-server.exe"), "-m", banc.MODELS[args.modele], "--device", "CUDA0",
               "-c", "73728", "-ctk", "q4_0", "-ctv", "q4_0", "-ub", "1024", "--lazy-mode", "on",
               "--cache-ram", "0", "--reasoning-budget", "2048", "-t", "12", "-np", "1", "-fa", "on",
               "--port", "8091", "--host", "127.0.0.1", "--fit", "off", "-ngl", "99", "-ncmoe", args.ncmoe,
               "--moe-cache-mib", "1024", "--moe-cache-cpu-share", "0.95"] + args.extra.split()
    (target / "command.json").write_text(json.dumps(command, indent=2))
    log_path = target / "server.log"
    with log_path.open("wb") as log:
        proc = subprocess.Popen(command, cwd=model_root, stdout=log, stderr=subprocess.STDOUT,
                                creationflags=subprocess.CREATE_NO_WINDOW)
        try:
            with requests.Session() as session:
                session.trust_env = False
                for _ in range(300):
                    if proc.poll() is not None:
                        raise RuntimeError(f"server exited {proc.returncode}")
                    try:
                        if session.get(URL + "/health", timeout=2).ok:
                            break
                    except requests.RequestException:
                        pass
                    time.sleep(1)
                else:
                    raise TimeoutError("server did not start")
                chat(session, URL, "Explique une sauvegarde.", False, 64)
                log.flush()
                n_before = len(parse(log_path.read_text(encoding="utf-8", errors="replace")))
                result = chat(session, URL, PROMPT, False, args.jetons)
                (target / "generation.json").write_text(json.dumps(result, indent=2))
                print("génération", result["timings"]["predicted_per_second"], "jetons/s,",
                      result["timings"]["predicted_n"], "jetons", gpu(), flush=True)
        finally:
            if proc.poll() is None:
                proc.terminate()
            proc.wait(timeout=30)

    rows = parse(log_path.read_text(encoding="utf-8", errors="replace"))
    # fenêtres entièrement dans la génération : on saute la première (préremplissage) et la dernière
    gen = windows(rows[n_before:])[1:-1]
    if not gen:
        raise SystemExit("pas assez de rapports pendant la génération")
    tot = {}
    for d in gen:
        for k, v in d.items():
            tot[k] = tot.get(k, 0) + v
    clock = tot["now_us"]
    tps = result["timings"]["predicted_per_second"]
    tokens = clock / 1e6 * tps
    synth = {
        "modele": args.modele, "extra": args.extra, "fenetres": len(gen), "horloge_s": clock / 1e6, "jetons_estimes": round(tokens),
        "jetons_s": tps, "ms_par_jeton": 1000 / tps,
        "part_graphe_cpu_pct": 100 * tot["graph_us"] / clock,
        "graphes_cpu_par_jeton": tot["graphs"] / tokens,
        "ops_ms_par_jeton": {k[3:]: round(v / 1000 / tokens, 3) for k, v in sorted(tot.items(), key=lambda kv: -kv[1])
                             if k.startswith("op.")},
        "mmid_ms_par_jeton": {k[5:]: round(v / 1000 / tokens, 3) for k, v in sorted(tot.items(), key=lambda kv: -kv[1])
                              if k.startswith("mmid.")},
    }
    synth["part_mul_mat_id_pct"] = 100 * tot.get("op.MUL_MAT_ID", 0) / clock
    (target / "synthese.json").write_text(json.dumps(synth, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(synth, indent=2, ensure_ascii=False))
    print(target)


if __name__ == "__main__":
    main()
