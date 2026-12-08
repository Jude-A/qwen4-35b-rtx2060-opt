"""Prepare a project-local CUDA 13 toolkit from NVIDIA redistributables."""
import argparse
import json
from pathlib import Path
import urllib.request
import zipfile

base = "https://developer.download.nvidia.com/compute/cuda/redist/"
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--only", nargs="*")
options = parser.parse_args()
root = Path(__file__).resolve().parent.parent / "downloads" / "cuda-13"
root.mkdir(parents=True, exist_ok=True)
manifest = json.load(urllib.request.urlopen(base + "redistrib_13.0.2.json"))
for name in ("cuda_nvcc", "cuda_cudart", "cuda_cccl", "cuda_crt", "libcublas", "libnvvm", "cuda_nvml_dev"):
    if options.only and name not in options.only:
        continue
    info = manifest[name]["windows-x86_64"]
    url = base + info["relative_path"]
    archive = root / Path(url).name
    if not archive.exists() or archive.stat().st_size != int(info["size"]):
        print("download", name, flush=True)
        urllib.request.urlretrieve(url, archive)
    print("extract", name, flush=True)
    with zipfile.ZipFile(archive) as z:
        prefix = z.namelist()[0].split("/")[0] + "/"
        for member in z.infolist():
            if member.is_dir() or not member.filename.startswith(prefix):
                continue
            target = root / member.filename[len(prefix):]
            target.parent.mkdir(parents=True, exist_ok=True)
            with z.open(member) as source, target.open("wb") as dest:
                while chunk := source.read(1024 * 1024):
                    dest.write(chunk)
    print("ready", name, flush=True)
