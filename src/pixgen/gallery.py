"""Gallery storage: every generated image is kept, indexed in index.json."""

from __future__ import annotations

import json
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from pathlib import Path

GALLERY_DIR = Path("gallery")
INDEX_FILE = GALLERY_DIR / "index.json"


@dataclass
class Entry:
    id: str
    file: str
    prompt: str
    parent: str | None
    seed: int
    steps: int
    created: str
    width: int = 200
    height: int = 200

    @property
    def path(self) -> Path:
        return GALLERY_DIR / self.file


def _load_index() -> list[dict]:
    if INDEX_FILE.exists():
        return json.loads(INDEX_FILE.read_text())
    return []


def _save_index(entries: list[dict]) -> None:
    GALLERY_DIR.mkdir(exist_ok=True)
    INDEX_FILE.write_text(json.dumps(entries, indent=2))


def next_id() -> str:
    entries = _load_index()
    return f"{len(entries) + 1:06d}"


def add_entry(entry: Entry) -> None:
    entries = _load_index()
    entries.append(asdict(entry))
    _save_index(entries)


def get_entry(image_id: str) -> Entry:
    for raw in _load_index():
        if raw["id"] == image_id:
            return Entry(**raw)
    raise KeyError(f"no image with id {image_id}")


def list_entries() -> list[Entry]:
    return [Entry(**raw) for raw in _load_index()]


def make_entry(
    prompt: str,
    parent: str | None,
    seed: int,
    steps: int,
    width: int = 200,
    height: int = 200,
) -> Entry:
    image_id = next_id()
    return Entry(
        id=image_id,
        file=f"{image_id}.png",
        prompt=prompt,
        parent=parent,
        seed=seed,
        steps=steps,
        created=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        width=width,
        height=height,
    )
