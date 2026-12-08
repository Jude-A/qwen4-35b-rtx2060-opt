"""Check 8k real context with the roomier expert placement."""
from datetime import datetime, timezone

import requests

from campagne import ROOT, gpu, long_sample, save, server


def main():
    source = ROOT.parent.parent / "Codex/2026-12-04/https-github-com-nbald-llama-cpp"
    directory = ROOT / "results" / datetime.now(timezone.utc).strftime("placement-long-%Y%m%dT%H%M%SZ")
    directory.mkdir()
    flags = ["--fit", "off", "-ngl", "99", "-ncmoe", "38", "--moe-cache-mib", "768",
             "--moe-cache-cpu-share", "0.95", "-t", "12"]
    with requests.Session() as session:
        session.trust_env = False
        with server(source, directory, "l38-m768", flags, session):
            result = long_sample(session, 8192, follow_up=True)
            result["gpu"] = gpu()
    save(directory / "result.json", result)
    print(result["recall_in_first_100_chars"], result["timings"]["predicted_per_second"], result["gpu"])
    print(directory)


if __name__ == "__main__":
    main()
