"""Résume les piles échantillonnées par Very Sleepy pendant le décodage."""
import argparse
from collections import Counter
import json
from pathlib import Path
import shlex
import zipfile

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument("capture",type=Path)
args=parser.parse_args()
with zipfile.ZipFile(args.capture) as archive:
    symbols={}
    for line in archive.read("Symbols.txt").decode(errors="replace").splitlines():
        try:
            address,module,name,*_=shlex.split(line)
            symbols[address]=(module,name)
        except ValueError:
            continue
    groups=Counter()
    for line in archive.read("Callstacks.txt").decode(errors="replace").splitlines():
        seconds,*addresses=line.split()
        seconds=float(seconds)
        frames=[symbols.get(address,("unknown","unknown")) for address in addresses]
        leaf=frames[0][1] if frames else ""
        modules={module for module,_ in frames}
        if leaf.startswith(("NtWait","ZwWait","ZwDelay","RtlDelay","ZwRemove")):
            group="blocked_threads"
        elif "libomp" in modules or "ggml-cpu-haswell" in modules:
            group="openmp_ggml_cpu"
        elif "nvcuda64" in modules:
            group="cuda_driver_cpu"
        else:
            group="other_active"
        groups[group]+=seconds
    stats=archive.read("Stats.txt").decode(errors="replace")
    duration=float(next(line.split(": ")[1] for line in stats.splitlines()
                        if line.startswith("Duration:")))
result={"capture_seconds":duration,"thread_wall_seconds":dict(groups),
        "approximate_openmp_cores":groups["openmp_ggml_cpu"]/duration,
        "sample_count":int(next(line.split(": ")[1] for line in stats.splitlines()
                                 if line.startswith("Samples:")))}
output=args.capture.with_name("cpu-decomposition.json")
output.write_text(json.dumps(result,indent=2),encoding="utf-8")
print(json.dumps(result,indent=2))
