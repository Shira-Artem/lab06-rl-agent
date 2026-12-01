"""Собрать реальные тяжёлые артефакты отдельно от Git."""

import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[1]


def main():
    directory = ROOT / "artifacts"
    directory.mkdir(exist_ok=True)
    groups = {
        "models.zip": [ROOT / "models"],
        "tensorboard-logs.zip": [ROOT / "runs"],
        "videos.zip": [ROOT / "results/videos"],
    }
    manifest = {}
    for name, sources in groups.items():
        output = directory / name
        files = sorted(path for source in sources for path in source.rglob("*") if path.is_file())
        if not files:
            raise FileNotFoundError(f"Нет файлов для {name}")
        with ZipFile(output, "w", compression=ZIP_DEFLATED) as archive:
            for path in files:
                archive.write(path, path.relative_to(ROOT).as_posix())
        manifest[name] = {
            "files": len(files),
            "bytes": output.stat().st_size,
            "sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
        }
    (directory / "SHA256SUMS.txt").write_text(
        "".join(f"{row['sha256']}  {name}\n" for name, row in manifest.items()), encoding="utf-8"
    )
    (ROOT / "results/release_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
