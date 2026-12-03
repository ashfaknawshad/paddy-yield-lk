from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def load_config(path: str | Path = ROOT / "configs" / "config.yaml") -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def project_path(relative: str) -> Path:
    p = ROOT / relative
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


@dataclass(frozen=True)
class Season:
    """A paddy cultivation season.

    Maha 2018/19 and Yala 2019 share cult_year 2019; Maha comes first.
    """

    name: str
    cult_year: int

    @property
    def label(self) -> str:
        if self.name == "Maha":
            return f"{self.cult_year - 1}/{str(self.cult_year)[-2:]} Maha"
        return f"{self.cult_year} Yala"

    @property
    def order(self) -> int:
        return self.cult_year * 2 + (0 if self.name == "Maha" else 1)


_SEASON_RE = re.compile(
    r"(?P<y1>(?:19|20)\d{2})(?:\s*[-_/]\s*(?P<y2>(?:19|20)?\d{2}))?\s*[-_ ]?\s*(?P<name>maha|yala)",
    re.IGNORECASE,
)
_SEASON_RE_REV = re.compile(
    r"(?P<name>maha|yala)(?:\s+season)?\s*[-_ ,:]*\s*(?P<y1>(?:19|20)\d{2})(?:\s*[-_/]\s*(?P<y2>(?:19|20)?\d{2}))?",
    re.IGNORECASE,
)


def parse_season(text: str) -> Season | None:
    """Parse a season from a file name, URL or table title."""
    text = re.sub(r"((?:19|20)\d{2})(\d{2})(?=\s*maha)", r"\1_\2", text, flags=re.IGNORECASE)
    m = _SEASON_RE.search(text) or _SEASON_RE_REV.search(text)
    if not m:
        return None
    name = m.group("name").capitalize()
    y1 = int(m.group("y1"))
    y2_raw = m.group("y2")
    if name == "Yala":
        return Season("Yala", y1)
    if y2_raw:
        y2 = int(y2_raw) if len(y2_raw) == 4 else (y1 // 100) * 100 + int(y2_raw)
        if y2 == y1 + 1:
            return Season("Maha", y2)
    return Season("Maha", y1 + 1)
