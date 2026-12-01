"""Скачать проверенные SHA-256 архивы Release в корень проекта."""

import argparse
import hashlib
import shutil
import urllib.request
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
REPOSITORY = "https://github.com/Shira-Artem/lab06-rl-agent"


def safe_extract(archive_path: Path, destination: Path):
    with ZipFile(archive_path) as archive:
        root = destination.resolve()
        for member in archive.infolist():
            if not (root / member.filename).resolve().is_relative_to(root):
                raise ValueError(f"Небезопасный путь в архиве: {member.filename}")
        archive.extractall(root)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models-only", action="store_true", help="Только модели для demo и evaluate.")
    parser.add_argument("--tag", default="v1.0")
    args = parser.parse_args()
    base = f"{REPOSITORY}/releases/download/{args.tag}"
    target = ROOT / "artifacts/downloads"
    target.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(f"{base}/SHA256SUMS.txt", timeout=60) as response:
        checksums = dict(
            (parts[1], parts[0]) for line in response.read().decode().splitlines() if len(parts := line.split()) == 2
        )
    names = ["models.zip"] if args.models_only else ["models.zip", "tensorboard-logs.zip", "videos.zip"]
    for name in names:
        path = target / name
        print(f"Downloading {name}...", flush=True)
        with urllib.request.urlopen(f"{base}/{name}", timeout=60) as response, path.open("wb") as file:
            shutil.copyfileobj(response, file)
        if hashlib.sha256(path.read_bytes()).hexdigest() != checksums[name]:
            raise ValueError(f"Неверная контрольная сумма: {path}")
        safe_extract(path, ROOT)
        print(f"Verified and extracted: {name}")


if __name__ == "__main__":
    main()
