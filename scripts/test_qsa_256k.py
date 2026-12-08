"""Test de justesse (greedy identique) et banc mémoire/vitesse QSA sparse kv_rows jusqu'à 256K."""
import argparse
import json
import os
import subprocess
import time
from pathlib import Path
import requests

ROOT = Path(__file__).resolve().parent.parent
MODEL = ROOT / "models/GSQ-RCO/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf"
OPT_RT = ROOT / "downloads/opt-qsa/llama-cuda"
PROD_RT = ROOT.parent.parent / "Codex/2026-12-04/https-github-com-nbald-llama-cpp/llama-cuda"
PORT = 8091
URL = f"http://127.0.0.1:{PORT}"


def gpu_free():
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.used,memory.free,temperature.gpu",
         "--format=csv,noheader,nounits"], text=True
    ).splitlines()[0]
    used, free, temp = map(int, out.split(","))
    return {"used_mib": used, "free_mib": free, "temp_c": temp}


def start_server(rt: Path, ctx: int, ub: int, cache_mib: int, extra_env=None, log_path: Path = None):
    cmd = [
        str(rt / "llama-server.exe"),
        "-m", str(MODEL),
        "--device", "CUDA0", "--fit", "off", "-ngl", "99",
        "-ot", r"blk\.(0|[2-9]|[1-3][0-9])\.ffn_(gate|up|down)_exps=CPU",
        "--moe-cache-mib", str(cache_mib), "--moe-cache-cpu-share", "0.95",
        "-c", str(ctx), "-ctk", "q4_0", "-ctv", "q4_0",
        "-ub", str(ub), "-b", str(max(ub, 1024)),
        "--lazy-mode", "on", "--cache-ram", "0", "--reasoning-budget", "2048",
        "-t", "12", "-np", "1", "-fa", "on",
        "--port", str(PORT), "--host", "127.0.0.1", "-lv", "4",
    ]
    env = dict(os.environ)
    if extra_env:
        env.update(extra_env)
    f = open(log_path, "wb") if log_path else subprocess.DEVNULL
    proc = subprocess.Popen(cmd, cwd=rt, stdout=f, stderr=subprocess.STDOUT,
                            env=env, creationflags=subprocess.CREATE_NO_WINDOW)
    s = requests.Session()
    s.trust_env = False
    for _ in range(180):
        if proc.poll() is not None:
            if log_path:
                f.close()
            raise RuntimeError(f"llama-server exited early with {proc.returncode}")
        try:
            if s.get(URL + "/health", timeout=2).ok:
                return proc, s, f
        except requests.RequestException:
            pass
        time.sleep(1)
    proc.terminate()
    if log_path:
        f.close()
    raise TimeoutError("llama-server startup timeout")


def run_long(s: requests.Session, length: int, n_predict: int = 128):
    def tokenize(text):
        r = s.post(URL + "/tokenize", json={"content": text, "add_special": False, "parse_special": True}, timeout=120)
        r.raise_for_status()
        return r.json()["tokens"]

    marker = "DOCUMENT_ICI"
    question = (f"Voici le registre. {marker}\n"
                "Quel est le code de contrôle ? Commence par le code exact puis explique en 4 phrases.")
    r = s.post(URL + "/apply-template", json={
        "messages": [{"role": "user", "content": question}],
        "chat_template_kwargs": {"enable_thinking": False},
    }, timeout=60)
    r.raise_for_status()
    before, after = r.json()["prompt"].split(marker)
    head = tokenize(before + "\nLe code de contrôle est SILEX-4827.\n")
    tail = tokenize(after)
    need = length - len(head) - len(tail)
    # Build filler in chunks so we can easily reach 256K tokens
    chunk_text = "".join(f"Ligne {i:05d} : dossier de maintenance classé au registre.\n" for i in range(500))
    chunk_toks = tokenize(chunk_text)
    filler = []
    block_idx = 0
    while len(filler) < need:
        filler.extend(chunk_toks)
        block_idx += 1
    ids = head + filler[:need] + tail
    assert len(ids) == length

    ans = s.post(URL + "/completion", json={
        "prompt": ids, "n_predict": n_predict, "temperature": 0, "seed": 42,
        "cache_prompt": False, "ignore_eos": True,
    }, timeout=3600)
    ans.raise_for_status()
    data = ans.json()
    t = data["timings"]
    return {
        "length": length,
        "prefill_s": round(t["prompt_ms"] / 1000, 2),
        "prefill_tps": round(t["prompt_per_second"], 1),
        "decode_tps": round(t["predicted_per_second"], 2),
        "recall": "SILEX-4827" in data["content"][:100],
        "content": data["content"],
        "vram": gpu_free(),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ctx", type=int, default=73728)
    ap.add_argument("--ub", type=int, default=1024)
    ap.add_argument("--cache", type=int, default=2048)
    ap.add_argument("--lengths", type=int, nargs="+", default=[8192])
    ap.add_argument("--n-predict", type=int, default=128)
    ap.add_argument("--compare", action="store_true", help="Compare dense (DISABLE=1) vs sparse kv_rows")
    ap.add_argument("--rt", type=Path, default=OPT_RT, help="Runtime llama-cuda directory")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    out_dir = args.out or (ROOT / "results" / time.strftime("qsa-kvrows-%Y%m%dT%H%M%S"))
    out_dir.mkdir(parents=True, exist_ok=True)

    modes = [("dense", {"LLAMA_QSA_KV_ROWS_DISABLE": "1"}), ("kvrows", {})] if args.compare else [("kvrows", {})]
    results = {}
    for name, env in modes:
        log_path = out_dir / f"{name}.log"
        print(f"=== {name} (ctx={args.ctx}, ub={args.ub}, cache={args.cache}) ===", flush=True)
        proc, s, f = start_server(args.rt, args.ctx, args.ub, args.cache, env, log_path)
        try:
            vram_init = gpu_free()
            print(f"  loaded VRAM: {vram_init}", flush=True)
            # warm up 1 short prompt
            s.post(URL + "/completion", json={"prompt": "Bonjour.", "n_predict": 16, "temperature": 0}, timeout=120)
            runs = []
            for L in args.lengths:
                res = run_long(s, L, args.n_predict)
                runs.append(res)
                print(f"  L={L}: prefill={res['prefill_s']}s ({res['prefill_tps']} t/s), "
                      f"decode={res['decode_tps']} t/s, recall={res['recall']}, vram={res['vram']}", flush=True)
            results[name] = {"vram_init": vram_init, "runs": runs}
        finally:
            proc.terminate()
            proc.wait(timeout=30)
            if f != subprocess.DEVNULL:
                f.close()
            time.sleep(2)
        # Extract compute buffer size from log
        txt = log_path.read_text(encoding="utf-8", errors="replace")
        for line in txt.splitlines():
            if any(k in line for k in ("CUDA0 KV buffer size", "CUDA0 compute buffer size", "CUDA0 RS buffer size")):
                print("  LOG:", line.strip(), flush=True)

    if args.compare and "dense" in results and "kvrows" in results:
        for r1, r2 in zip(results["dense"]["runs"], results["kvrows"]["runs"]):
            same = r1["content"] == r2["content"]
            print(f"Compare L={r1['length']}: exact_match={same} | "
                  f"prefill {r1['prefill_s']}s -> {r2['prefill_s']}s | "
                  f"decode {r1['decode_tps']} -> {r2['decode_tps']} t/s")
            if not same:
                print("  DENSE :", repr(r1["content"][:200]))
                print("  KVROWS:", repr(r2["content"][:200]))

    (out_dir / "results.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved to {out_dir}")


if __name__ == "__main__":
    main()
