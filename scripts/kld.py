"""Divergence KL et accord top-1 de quants face à la référence Q8_0 (phase 2 du plan).

1) python scripts/kld.py reference     -> calcule une fois les logits Q8_0 sur le corpus figé
2) python scripts/kld.py iq2xxs iq3xxs -> compare chaque candidat à ces logits

Corpus : results/qualite-corpus/corpus.txt (16 blocs de 2 048 jetons, voir son README).
Tous les experts restent côté CPU (-ncmoe 40) : le placement ne change pas le calcul.
"""
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EXE = ROOT.parent.parent / "Codex/2026-12-04/https-github-com-nbald-llama-cpp/llama-cuda/llama-perplexity.exe"
CORPUS = ROOT / "results/qualite-corpus/corpus.txt"
OUT = ROOT / "results/qualite-kld"
BASE = OUT / "q8_0.kld"
MODELS = {
    "q8_0": ROOT / "models/Q8_0/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf",
    "iq2xxs": ROOT.parent.parent / "Codex/2026-12-04/https-github-com-nbald-llama-cpp/models/UD-IQ2_XXS/"
                                   "Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf",
    "q2kxl": ROOT / "models/UD-Q2_K_XL/Qwen4-35B-A3B-UD-Q2_K_XL-00001-of-00002.gguf",
    "iq3xxs": ROOT / "models/UD-IQ3_XXS/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf",
    "gsq3xxs": ROOT / "models/GSQ-RCO/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf",
    "gsq2kxl": ROOT / "models/GSQ-RCO/Qwen4-35B-A3B-GSQ-RCO-Q2_K_XL-00001-of-00002.gguf",
}
COMMON = ["-f", str(CORPUS), "-c", "2048", "--chunks", "16", "-b", "2048", "-ub", "2048",
          "--fit", "off", "-ngl", "99", "-ncmoe", "40", "-fa", "on", "-t", "12", "--lazy-mode", "on"]
KEYS = {
    "ppl": r"Mean PPL\(Q\)\s*:\s*([\d.]+)",
    "kld_moyenne": r"Mean\s+KLD:\s*([\d.]+)",
    "kld_p99": r"99\.0%\s+KLD:\s*([\d.]+)",
    "kld_max": r"Maximum KLD:\s*([\d.]+)",
    "top1_identique_pct": r"Same top p:\s*([\d.]+)",
}


def run(name, args):
    OUT.mkdir(parents=True, exist_ok=True)
    log = OUT / f"{name}.log"
    cmd = [str(EXE), "-m", str(MODELS[name]), *COMMON, *args]
    (OUT / f"{name}-command.txt").write_text(subprocess.list2cmdline(cmd), encoding="utf-8")
    with log.open("w", encoding="utf-8", errors="replace") as f:
        rc = subprocess.run(cmd, cwd=EXE.parent, stdout=f, stderr=subprocess.STDOUT).returncode
    text = log.read_text(encoding="utf-8", errors="replace")
    found = {k: (float(m.group(1)) if (m := re.search(p, text)) else None) for k, p in KEYS.items()}
    print(name, "rc", rc, found, flush=True)
    return found


def main():
    names = sys.argv[1:] or ["reference"]
    for name in names:
        if name == "reference":
            run("q8_0", ["--kl-divergence-base", str(BASE)])
        else:
            if not BASE.exists():
                sys.exit("Logits de référence absents : lancer d'abord 'reference'.")
            run(name, ["--kl-divergence-base", str(BASE), "--kl-divergence"])


if __name__ == "__main__":
    main()
