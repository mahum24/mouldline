"""Download the two public surface-inspection sources MouldLine is built on.

Neither is bundled with the repository. Both are photographs of real parts
coming off real production, which is the only kind of image this question can
be answered with.

  KolektorSDD2 (CC BY-NC-SA 4.0), 3,335 images of a production surface with
  pixel-level defect annotations, collected on the line it belongs to.

  Magnetic tile defects (Huang et al.), a second surface photographed by
  different equipment, used only to ask whether a detector trained on the
  first one travels.
"""
from __future__ import annotations

import hashlib
import sys
import zipfile
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"

SOURCES = {
    "KolektorSDD2.zip": "https://go.vicos.si/kolektorsdd2",
    "magnetic_tile.zip": (
        "https://codeload.github.com/abin24/Magnetic-tile-defect-datasets."
        "/zip/refs/heads/master"
    ),
}

AGENT = {"User-Agent": "mouldline/1.0 (research dataset fetch)"}
STEP = 32 << 20


def download(name: str, url: str) -> Path:
    target = RAW / name
    if target.exists() and target.stat().st_size > 1024:
        print(f"  have {name} ({target.stat().st_size:,} bytes)")
        return target
    RAW.mkdir(parents=True, exist_ok=True)
    part = target.with_suffix(target.suffix + ".part")
    digest = hashlib.sha256()
    written = next_mark = 0
    with requests.get(url, stream=True, timeout=300, headers=AGENT) as response:
        response.raise_for_status()
        with part.open("wb") as handle:
            for chunk in response.iter_content(1 << 20):
                handle.write(chunk)
                digest.update(chunk)
                written += len(chunk)
                if written >= next_mark:
                    print(f"  {name} {written:,} bytes", file=sys.stderr, flush=True)
                    next_mark = written + STEP
    part.rename(target)
    print(f"  got {name} ({written:,} bytes, sha256 {digest.hexdigest()[:16]})")
    return target


def unpack(archive: Path, into: Path) -> None:
    if into.exists() and any(into.iterdir()):
        print(f"  have {into.name} unpacked")
        return
    into.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as zf:
        zf.extractall(into)
    print(f"  unpacked {archive.name} into {into.name}")


def main() -> None:
    for name, url in SOURCES.items():
        download(name, url)
    unpack(RAW / "KolektorSDD2.zip", RAW / "ksdd2")
    unpack(RAW / "magnetic_tile.zip", RAW / "magnetic")
    print(
        "\nThe archives can be deleted once unpacked; nothing reads them again."
    )


if __name__ == "__main__":
    main()
