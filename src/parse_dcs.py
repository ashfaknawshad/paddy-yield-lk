"""Parse DCS paddy PDFs into a tidy long table (one row per season x district x scheme).

Each DCS table row has 13 numbers per district:
    sown extent      : major, minor, rainfed, all
    harvested extent : major, minor, rainfed, all
    average yield    : major, minor, rainfed, average
    total production

Rows that do not have exactly 13 numbers, or that fail the consistency checks,
are written to a review file instead of being guessed.

Usage:
    python -m src.parse_dcs
"""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd
import pdfplumber

from src.districts import normalise_district
from src.utils import Season, load_config, parse_season, project_path

SCHEMES = ("major", "minor", "rainfed")
WIDE_COLUMNS = [
    "sown_major", "sown_minor", "sown_rainfed", "sown_all",
    "harv_major", "harv_minor", "harv_rainfed", "harv_all",
    "yield_major", "yield_minor", "yield_rainfed", "yield_all",
    "production_mt",
]
ROW_RE = re.compile(r"^(?P<name>[A-Za-z][A-Za-z .'\-]*?)\s+(?P<nums>[\d,.\-*\s]+)$")
NUM_TOKEN = re.compile(r"^(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?\*?$|^-+$")


def parse_number(token: str) -> float:
    token = token.strip().rstrip("*")
    if set(token) <= {"-"}:
        return 0.0
    return float(token.replace(",", ""))


def parse_row(line: str) -> tuple[str, list[float]] | None:
    """Return (district, numbers) for a table row, or None if the line is not a district row."""
    m = ROW_RE.match(line.strip())
    if not m:
        return None
    district = normalise_district(m.group("name"))
    if district is None:
        return None
    tokens = m.group("nums").split()
    if not tokens or not all(NUM_TOKEN.match(t) for t in tokens):
        return None
    return district, [parse_number(t) for t in tokens]


def check_row(r: dict) -> list[str]:
    problems = []
    parts_sown = r["sown_major"] + r["sown_minor"] + r["sown_rainfed"]
    parts_harv = r["harv_major"] + r["harv_minor"] + r["harv_rainfed"]
    if r["sown_all"] > 0 and abs(parts_sown - r["sown_all"]) > max(5, 0.02 * r["sown_all"]):
        problems.append("sown parts do not sum to total")
    if r["harv_all"] > 0 and abs(parts_harv - r["harv_all"]) > max(5, 0.02 * r["harv_all"]):
        problems.append("harvested parts do not sum to total")
    if r["harv_all"] > r["sown_all"] * 1.02 + 5:
        problems.append("harvested exceeds sown")
    expected_prod = r["harv_all"] * r["yield_all"] / 1000
    if r["production_mt"] > 0 and abs(expected_prod - r["production_mt"]) > max(50, 0.06 * r["production_mt"]):
        problems.append("production != harvested x yield")
    if r["yield_all"] and not 500 <= r["yield_all"] <= 8000:
        problems.append("average yield outside 500-8000 kg/ha")
    return problems


def detect_season(first_page_text: str, filename: str) -> tuple[Season | None, str]:
    title = re.sub(r"\s+", " ", first_page_text[:600])
    s = parse_season(title)
    if s:
        return s, "pdf_title"
    s = parse_season(filename)
    return s, "filename" if s else "unknown"


def parse_pdf(path: Path) -> tuple[list[dict], list[dict]]:
    rows, review = [], []
    with pdfplumber.open(path) as pdf:
        pages = [p.extract_text() or "" for p in pdf.pages]
    full = "\n".join(pages)
    season, source = detect_season(pages[0] if pages else "", path.name)
    meta = {"source_file": path.name, "season_source": source}

    if re.search(r"\bacres?\b|bushels?", full, re.IGNORECASE) and not re.search(r"hectare", full, re.IGNORECASE):
        review.append({**meta, "line": "", "problem": "imperial units, skipped"})
        return rows, review
    if season is None:
        review.append({**meta, "line": "", "problem": "season not found"})
        return rows, review

    seen = set()
    for line in full.splitlines():
        parsed = parse_row(line)
        if parsed is None:
            continue
        district, nums = parsed
        base = {**meta, "season": season.name, "cult_year": season.cult_year, "district": district}
        if len(nums) != len(WIDE_COLUMNS):
            review.append({**base, "line": line, "problem": f"{len(nums)} numbers, expected 13"})
            continue
        if district in seen:
            review.append({**base, "line": line, "problem": "duplicate district in file"})
            continue
        record = {**base, **dict(zip(WIDE_COLUMNS, nums))}
        problems = check_row(record)
        if problems:
            review.append({**base, "line": line, "problem": "; ".join(problems)})
            continue
        seen.add(district)
        rows.append(record)
    return rows, review


def to_long(wide: pd.DataFrame) -> pd.DataFrame:
    parts = []
    for scheme in SCHEMES:
        part = wide[["cult_year", "season", "district", "source_file"]].copy()
        part["scheme"] = scheme
        part["sown_ha"] = wide[f"sown_{scheme}"]
        part["harvested_ha"] = wide[f"harv_{scheme}"]
        part["avg_yield_kg_ha"] = wide[f"yield_{scheme}"]
        parts.append(part)
    long = pd.concat(parts, ignore_index=True)
    long = long[(long["sown_ha"] > 0) & (long["avg_yield_kg_ha"] > 0)].copy()
    long["season_label"] = [Season(s, y).label for s, y in zip(long["season"], long["cult_year"])]
    long["season_order"] = [Season(s, y).order for s, y in zip(long["season"], long["cult_year"])]
    long["production_mt"] = (long["harvested_ha"] * long["avg_yield_kg_ha"] / 1000).round(1)
    cols = ["cult_year", "season", "season_label", "season_order", "district", "scheme",
            "sown_ha", "harvested_ha", "avg_yield_kg_ha", "production_mt", "source_file"]
    return long[cols].sort_values(["season_order", "district", "scheme"]).reset_index(drop=True)


def main() -> None:
    cfg = load_config()
    pdf_dir = project_path(cfg["paths"]["raw_pdfs"] + "/x").parent
    pdfs = sorted(pdf_dir.glob("*.pdf"))
    if not pdfs:
        raise SystemExit(f"no PDFs in {pdf_dir}; run python -m src.download_dcs first")

    all_rows, all_review = [], []
    for pdf in pdfs:
        rows, review = parse_pdf(pdf)
        all_rows += rows
        all_review += review
        print(f"{pdf.name:45s} rows={len(rows):3d} review={len(review):3d}")

    wide = pd.DataFrame(all_rows)
    if wide.empty:
        raise SystemExit("no rows parsed; check the review file")
    dup = wide.duplicated(["season", "cult_year", "district"], keep=False)
    if dup.any():
        print(f"warning: {dup.sum()} rows appear in more than one PDF; keeping the first")
        wide = wide.drop_duplicates(["season", "cult_year", "district"], keep="first")

    long = to_long(wide)
    out = project_path(cfg["paths"]["dcs_interim"])
    long.to_csv(out, index=False)
    wide.to_csv(out.with_name("dcs_paddy_wide.csv"), index=False)
    review_path = project_path(cfg["paths"]["dcs_review"])
    pd.DataFrame(all_review).to_csv(review_path, index=False)

    n_seasons = long[["season", "cult_year"]].drop_duplicates().shape[0]
    print(f"\n{len(long)} rows, {n_seasons} seasons, {long['district'].nunique()} districts -> {out}")
    print(f"{len(all_review)} lines need review -> {review_path}")


if __name__ == "__main__":
    main()
