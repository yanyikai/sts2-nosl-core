"""Fetch the public SDK and policy weights into the private Inspire run directory."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
from concurrent.futures import ThreadPoolExecutor

SDK = "9.0.321"
SDK_SHA512 = "612bae8e90be6e69b65b904647b88a28d0d8c4d79ed4b208d9fdfa61ab34be57e6fd018ab46c3897dc08aad203380130e6af3e748f742a09aa11f8f189cab7e8"
FOOL = "FOOL-s44fr4-h15-v255133-ema.pt"
FOOL_SHA256 = "579f2cad5bc2076ba39a35d7050fe924ad33d67e2e74370f56037322ac9d52c0"


def fetch(path, urls, algorithm, expected):
    def valid(p):
        if not p.is_file():
            return False
        with p.open("rb") as f:
            return hashlib.file_digest(f, algorithm).hexdigest() == expected
    if valid(path):
        return
    tmp = path.with_suffix(path.suffix + ".part")
    for url in urls:
        proc = subprocess.run(["curl", "-fsSL", "--retry", "2", "--connect-timeout", "12",
                               "--max-time", "420", "-o", str(tmp), url])
        if proc.returncode == 0 and valid(tmp):
            tmp.replace(path)
            print(path.name, "verified", flush=True)
            return
    raise RuntimeError(f"Could not obtain {path.name} with the pinned {algorithm}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("kind", choices=["sdk", "weights"])
    p.add_argument("--manifest", type=Path)
    args = p.parse_args()
    os.umask(0o077)
    if args.kind == "sdk":
        archive = Path(f"dotnet-sdk-{SDK}-linux-x64.tar.gz")
        urls = [f"https://{domain}/dotnet/Sdk/{SDK}/{archive}" for domain in
                ("dotnetcli.blob.core.windows.net", "builds.dotnet.microsoft.com")]
        fetch(archive, urls, "sha512", SDK_SHA512)
        Path("dotnet").mkdir(exist_ok=True)
        subprocess.run(["tar", "-xzf", archive, "-C", "dotnet"], check=True)
    else:
        if args.manifest is None:
            p.error("--manifest requires the tagged SpireNet v2.1 manifest")
        manifest = args.manifest.read_bytes()
        if hashlib.sha256(manifest).hexdigest() != "d9cf422fbe83d9ba0c4fb5eb88ba74dc43cec5da2631919802b2f7436ff02254":
            raise ValueError("Unexpected SpireNet v2.1 manifest")
        items = [(row["file"], row["sha256"], "spirenet/releases/download/v2.1")
                 for row in json.loads(manifest)["models"] if row["character"] != "FOOL"]
        items.append((FOOL, FOOL_SHA256, "spire-advisor/releases/download/v1.7.2"))
        Path("weights").mkdir(exist_ok=True)
        def weight(item):
            name, sha, location = item
            fetch(Path("weights", name), [f"https://github.com/YuuLuo/{location}/{name}"], "sha256", sha)
        with ThreadPoolExecutor(max_workers=3) as pool:
            list(pool.map(weight, items))
