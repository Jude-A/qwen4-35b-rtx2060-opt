"""Banc unique : variantes de serveur comparées dans un ordre encadré (A B B A ...).

Chaque passage démarre un serveur neuf sur 8091, chauffe, mesure les deux prompts
courts, puis (option) un document de N jetons réels. Pendant les requêtes, il relève
la RAM disponible, les pages lues sur disque (défauts de page durs) et la VRAM libre.

Exemple :
    python scripts/banc.py --ordre A B B A --long 8192 \
        --variante A= --variante "B=-ub 1024 --moe-cache-mib 768"
"""
import argparse
import ctypes as ct
from datetime import datetime, timezone
import json
from pathlib import Path
import os
import shlex
import statistics
import threading
import time

import requests

from bench_chat import PROMPTS, chat
import campagne
from campagne import ROOT, gpu, long_sample, save

SOURCE = ROOT.parent.parent / "Codex/2026-12-04/https-github-com-nbald-llama-cpp"
MODELS = {
    "iq2xxs": str(SOURCE / "models/UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf"),
    "q2kxl": str(ROOT / "models/UD-Q2_K_XL/Qwen4-35B-A3B-UD-Q2_K_XL-00001-of-00002.gguf"),
    "iq3xxs": str(ROOT / "models/UD-IQ3_XXS/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf"),
    "gsq3xxs": str(ROOT / "models/GSQ-RCO/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf"),
    "gsq2kxl": str(ROOT / "models/GSQ-RCO/Qwen4-35B-A3B-GSQ-RCO-Q2_K_XL-00001-of-00002.gguf"),
}
# Profil du chat de production, sauf --cache-ram 0 (mesures sans cache de prompts).
BASE = {"-c": "73728", "-ctk": "q8_0", "-ctv": "q8_0", "-ub": "256", "--lazy-mode": "on",
        "--cache-ram": "0", "--reasoning-budget": "2048", "-t": "12", "-np": "1", "-fa": "on",
        "--fit": "off", "-ngl": "99", "-ncmoe": "36", "--moe-cache-mib": "1024",
        "--moe-cache-cpu-share": "0.95"}


def flags(override):
    """Applique 'flag valeur' par-dessus BASE ; 'flag -' retire le flag ; un flag seul est booléen."""
    merged = dict(BASE)
    tokens = shlex.split(override)
    i = 0
    while i < len(tokens):
        key = tokens[i]
        nxt = tokens[i + 1] if i + 1 < len(tokens) else None
        value = nxt if nxt is not None and (nxt == "-" or not nxt.startswith("-")) else None
        if value == "-":
            merged.pop(key, None)
        else:
            merged[key] = value
        i += 2 if value is not None else 1
    out = []
    for key, value in merged.items():
        out += [key] if value is None else [key, value]
    return out


class Pdh:
    """Compteurs système Windows par noms anglais (indépendants de la langue)."""
    def __init__(self, paths):
        self.pdh = ct.WinDLL("pdh.dll")
        self.query = ct.c_void_p()
        if self.pdh.PdhOpenQueryW(None, None, ct.byref(self.query)):
            raise RuntimeError("PdhOpenQuery")
        self.counters = {}
        for name, path in paths.items():
            handle = ct.c_void_p()
            if self.pdh.PdhAddEnglishCounterW(self.query, path, None, ct.byref(handle)):
                raise RuntimeError(path)
            self.counters[name] = handle
        self.pdh.PdhCollectQueryData(self.query)

    def read(self):
        class Value(ct.Structure):
            _fields_ = [("status", ct.c_ulong), ("pad", ct.c_ulong), ("value", ct.c_double)]
        self.pdh.PdhCollectQueryData(self.query)
        row = {}
        for name, handle in self.counters.items():
            v = Value()
            rc = self.pdh.PdhGetFormattedCounterValue(handle, 0x200, None, ct.byref(v))
            row[name] = v.value if rc == 0 else None
        return row

    def close(self):
        self.pdh.PdhCloseQuery(self.query)


class Sampler:
    def __init__(self):
        self.pdh = Pdh({"ram_dispo_mo": r"\Memory\Available MBytes",
                        "pages_lues_s": r"\Memory\Pages Input/sec"})
        self.rows, self.stop = [], threading.Event()
        self.t0 = time.monotonic()
        self.thread = threading.Thread(target=self.run, daemon=True)

    def run(self):
        while not self.stop.wait(1.0):
            row = self.pdh.read()
            row["t"] = round(time.monotonic() - self.t0, 1)
            self.rows.append(row)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.stop.set()
        self.thread.join()
        self.pdh.close()

    def summary(self):
        ram = [r["ram_dispo_mo"] for r in self.rows if r["ram_dispo_mo"] is not None]
        pages = [r["pages_lues_s"] for r in self.rows if r["pages_lues_s"] is not None]
        return {"ram_dispo_min_mo": min(ram) if ram else None,
                "pages_lues_total": round(sum(pages)) if pages else None,
                "pages_lues_max_s": round(max(pages)) if pages else None}


BINAIRE = None  # dossier contenant llama-cuda/, None = SOURCE (production)

# Profil du chat en vigueur (6 déc. 2026, 22 h 45), à passer en surcharge : GSQ-RCO IQ3_XXS, couche 1 sur la RTX.
# 2026-12-07 : couches 37-39 au CPU, cache MoE 2 048 Mio (ancien PROD : couches 37-39 sur la RTX, cache 1 024)
PROD = ("-ub 1024 -ctk q4_0 -ctv q4_0 -ncmoe - "
        r"-ot 'blk\.(0|[2-9]|[1-3][0-9])\.ffn_(gate|up|down)_exps=CPU' --moe-cache-mib 2048")


def split_env(extra):
    """Retire les jetons 'ENV:NOM=VALEUR' des surcharges et les renvoie à part."""
    env, rest = {}, []
    for tok in shlex.split(extra):
        if tok.startswith("BIN:"):
            env["__BIN__"] = tok[4:]
        elif tok.startswith("ENV:"):
            k, v = tok[4:].split("=", 1)
            env[k] = v
        else:
            rest.append(shlex.quote(tok))
    return env, " ".join(rest)


def passage(session, directory, label, model, extra, tokens, longs):
    extra = extra.replace("%PROD", PROD)
    env, extra = split_env(extra)
    command_flags = flags(extra)
    result = {"label": label, "model": model, "flags": command_flags, "env": env}
    binary = Path(env.pop("__BIN__", BINAIRE or SOURCE))
    if not Path(binary).is_absolute():
        binary = ROOT / binary
    result["binaire"] = str(binary)
    saved = {k: os.environ.get(k) for k in env}
    os.environ.update(env)
    try:
        return _passage(session, directory, label, model, command_flags, tokens, longs, result, binary)
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def _passage(session, directory, label, model, command_flags, tokens, longs, result, binary):
    with campagne.server(binary, directory, label, command_flags, session, model=MODELS[model]):
        result["vram_apres_chargement"] = gpu()
        chat(session, campagne.URL, "Explique en deux phrases ce qu'est une sauvegarde.", False, 24)
        with Sampler() as s:
            samples = {k: chat(session, campagne.URL, p, t, tokens) for k, p, t in PROMPTS}
        result["court"] = {
            "jetons_s": sum(x["usage"]["completion_tokens"] for x in samples.values()) * 1000
            / sum(x["timings"]["predicted_ms"] for x in samples.values()),
            "samples": samples, "memoire": s.summary(), "vram": gpu()}
        for n in longs:
            with Sampler() as s:
                data = long_sample(session, n)
            t = data["timings"]
            result[f"long{n}"] = {"prefill_s": t["prompt_ms"] / 1000, "prefill_jetons_s": t["prompt_per_second"],
                                  "decode_jetons_s": t["predicted_per_second"],
                                  "rappel": data["recall_in_first_100_chars"],
                                  "tokens_evaluated": data["tokens_evaluated"],
                                  "contenu_debut": data["content"][:200],
                                  "memoire": s.summary(), "echantillons": s.rows, "vram": gpu()}
    save(directory / f"{label}.json", result)
    line = f"{label}: court {result['court']['jetons_s']:.2f} j/s"
    for n in longs:
        r = result[f"long{n}"]
        line += (f" | {n}: prefill {r['prefill_s']:.1f} s ({r['prefill_jetons_s']:.0f} j/s),"
                 f" decode {r['decode_jetons_s']:.2f}, rappel {r['rappel']},"
                 f" RAM min {r['memoire']['ram_dispo_min_mo']} Mo, pages {r['memoire']['pages_lues_total']}")
    print(line, flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--variante", action="append", required=True,
                        help="NOM=surcharges, ex. 'B=-ub 1024 --moe-cache-mib 768'")
    parser.add_argument("--ordre", nargs="+", required=True)
    parser.add_argument("--modele", default="iq2xxs", choices=MODELS)
    parser.add_argument("--jetons", type=int, default=512)
    parser.add_argument("--long", type=int, nargs="*", default=[8192])
    parser.add_argument("--nom", default="banc")
    parser.add_argument("--binaire", default=None, help="dossier contenant llama-cuda/ (défaut : SOURCE, binaires de production)")
    args = parser.parse_args()
    global BINAIRE
    BINAIRE = args.binaire
    variants = dict(v.split("=", 1) for v in args.variante)
    model_of = {}
    for name, extra in list(variants.items()):
        if extra.startswith("@"):  # NOM=@modele surcharges
            model, _, rest = extra[1:].partition(" ")
            model_of[name], variants[name] = model, rest
    directory = ROOT / "results" / datetime.now(timezone.utc).strftime(f"{args.nom}-%Y%m%dT%H%M%SZ")
    directory.mkdir()
    save(directory / "plan.json", vars(args))
    results = {n: [] for n in variants}
    with requests.Session() as session:
        session.trust_env = False
        for i, name in enumerate(args.ordre):
            try:
                r = passage(session, directory, f"{i}-{name}", model_of.get(name, args.modele),
                            variants[name], args.jetons, args.long)
                results[name].append(r)
            except Exception as error:  # une variante qui ne charge pas ne bloque pas les autres
                print(f"{i}-{name}: ÉCHEC {error!r}", flush=True)
                results[name].append({"erreur": repr(error)})
    synth = {}
    for name, runs in results.items():
        ok = [r for r in runs if "court" in r]
        synth[name] = {"surcharges": variants[name], "court_mediane": statistics.median(
            [r["court"]["jetons_s"] for r in ok]) if ok else None}
        for n in args.long:
            vals = [r[f"long{n}"] for r in ok if f"long{n}" in r]
            if vals:
                synth[name][f"prefill{n}_s_mediane"] = statistics.median(v["prefill_s"] for v in vals)
                synth[name][f"decode{n}_mediane"] = statistics.median(v["decode_jetons_s"] for v in vals)
    save(directory / "synthese.json", synth)
    print(json.dumps(synth, ensure_ascii=False, indent=1))
    print(directory)


if __name__ == "__main__":
    main()
