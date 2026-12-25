"""The two sources, and every choice made about them.

KolektorSDD2 is the one the question is really asked on: 3,335 photographs of
a surface coming off a production line, with the defects drawn in by the people
who ran it. Its own train and test folders are used as published, and a
validation split is carved out of the training folder by image so that nothing
is chosen on the test folder.

The magnetic tile set is a second surface photographed by different equipment.
It is never trained on. It is there to answer one question: does a detector
fitted on one product work on another, which is what a company is really
asking when it wants the line automated.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"

#: Images held back from the training folder, chosen by a hash of the file
#: name so the split can be reproduced from the repository alone.
VALIDATION_SHARE = 0.25

MAGNETIC_CLEAN = "MT_Free"


@dataclass
class Item:
    image_path: Path
    mask_path: Path | None
    defective: bool
    source: str

    @property
    def name(self) -> str:
        return self.image_path.stem

    def image(self) -> np.ndarray:
        return np.asarray(Image.open(self.image_path))

    def mask(self) -> np.ndarray:
        if self.mask_path is None:
            image = self.image()
            return np.zeros(image.shape[:2], dtype=bool)
        return np.asarray(Image.open(self.mask_path)) > 0


def _require(path: Path) -> Path:
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing. Run: python scripts/fetch.py")
    return path


def _stable_share(name: str) -> float:
    digest = hashlib.sha256(name.encode()).hexdigest()[:8]
    return int(digest, 16) / 0xFFFFFFFF


def ksdd2(split: str) -> list[Item]:
    """The published split, read straight off disk.

    An image is defective when its annotation holds a marked pixel. There is
    no separate label file and none is needed.
    """
    folder = _require(RAW / "ksdd2" / split)
    items: list[Item] = []
    for mask_path in sorted(folder.glob("*_GT.png")):
        image_path = folder / f"{mask_path.stem[:-3]}.png"
        if not image_path.exists():
            continue
        marked = bool((np.asarray(Image.open(mask_path)) > 0).any())
        items.append(Item(image_path, mask_path, marked, "ksdd2"))
    return items


def ksdd2_fit_and_check() -> tuple[list[Item], list[Item]]:
    """Training folder divided into what is fitted and what settings are chosen on."""
    items = ksdd2("train")
    fit = [i for i in items if _stable_share(i.name) >= VALIDATION_SHARE]
    check = [i for i in items if _stable_share(i.name) < VALIDATION_SHARE]
    return fit, check


def magnetic(limit: int | None = None) -> list[Item]:
    """The second surface, every category, defective and clean."""
    root = _require(RAW / "magnetic")
    base = next(root.glob("Magnetic-tile-defect*"), root)
    items: list[Item] = []
    for folder in sorted(p for p in base.iterdir() if p.is_dir() and p.name.startswith("MT_")):
        images = sorted((folder / "Imgs").glob("*.jpg"))
        for image_path in images:
            mask_path = image_path.with_suffix(".png")
            items.append(
                Item(
                    image_path,
                    mask_path if mask_path.exists() else None,
                    folder.name != MAGNETIC_CLEAN,
                    "magnetic",
                )
            )
    items.sort(key=lambda i: i.name)
    return items[:limit] if limit else items


def counts(items: list[Item]) -> dict:
    defective = sum(1 for i in items if i.defective)
    return {
        "images": len(items),
        "defective": defective,
        "clean": len(items) - defective,
        "defect_rate": round(defective / len(items), 4) if items else None,
    }
