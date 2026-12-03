"""Parse DCS paddy PDFs into a tidy long table (one row per season x district x scheme).

Each DCS table row has 14 numbers per district:
    gross extent sown      (ha) : major, minor, rainfed, all
    gross extent harvested (ha) : major, minor, rainfed, all
    average yield per nett ha (kg): major, minor, rainfed, average
    nett extent harvested  (ha)
    total production       (MT)

Older PDFs draw each digit as a separate glyph with stray space glyphs in between,
so text is rebuilt from character positions instead of pdfplumber's default text.

Rows that do not have exactly 14 numbers, or that fail the consistency checks,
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
    "nett_harv_all", "production_mt",
]
NUM_TOKEN = re.compile(r"^(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?\*?$|^[-_]+$")


def parse_number(token: str) -> float:
    token = token.strip().rstrip("*")
    if set(token) <= {"-", "_"}:
        return 0.0
    return float(token.replace(",", ""))


def _dedupe_overprint(chars: list[dict]) -> list[dict]:
    """Drop glyphs drawn twice at (almost) the same spot, as in fake-bold text."""
    kept: list[dict] = []
    for c in sorted(chars, key=lambda c: (round(c["top"]), c["x0"])):
        if any(k["text"] == c["text"] and abs(k["x0"] - c["x0"]) < 1.0 and abs(k["top"] - c["top"]) < 1.0
               for k in kept[-4:]):
            continue
        kept.append(c)
    return kept


def _is_number(token: str) -> bool:
    return bool(NUM_TOKEN.match(token))


Token = tuple[str, float]


def page_rows(page, gap: float = 3.0, y_tol: float = 1.5, merge_tol: float = 4.0) -> list[list[Token]]:
    """Rebuild table rows from glyph positions as (text, right_edge_x) tokens.

    Space glyphs are ignored. Glyphs closer than `gap` points join into one token;
    wider gaps split columns. Dash and underscore "nil" markers sit lower than the
    digits, so they are attached to the row whose vertical span contains them. A district name printed slightly above
    or below its numbers (within `merge_tol` points) is joined back onto that row.
    """
    chars = _dedupe_overprint([c for c in page.chars if c["text"].strip()])
    marks = [c for c in chars if c["text"] in "-_"]
    chars = sorted((c for c in chars if c["text"] not in "-_"), key=lambda c: c["top"])
    groups: list[list] = []
    for c in chars:
        if groups and abs(groups[-1][0] - c["top"]) <= y_tol:
            groups[-1][1].append(c)
        else:
            groups.append([c["top"], [c]])
    spans = [(min(c["top"] for c in cs), max(c["bottom"] for c in cs)) for _, cs in groups]
    for m in marks:
        mid = (m["top"] + m["bottom"]) / 2
        inside = [i for i, (a, b) in enumerate(spans) if a - 1 <= mid <= b + 1]
        if inside:
            i = min(inside, key=lambda k: abs((spans[k][0] + spans[k][1]) / 2 - mid))
            groups[i][1].append(m)
    rows: list[tuple[float, list[Token]]] = []
    for y, cs in groups:
        cs.sort(key=lambda c: c["x0"])
        tokens: list[list] = []
        prev = None
        for c in cs:
            if prev is not None and c["x0"] - prev["x1"] < gap:
                tokens[-1][0] += c["text"]
                tokens[-1][1] = c["x1"]
            else:
                tokens.append([c["text"], c["x1"]])
            prev = c
        rows.append((y, [(t, x) for t, x in tokens]))

    used: set[int] = set()
    for i, (y, toks) in enumerate(rows):
        texts = [t for t, _ in toks]
        first_num = next((k for k, t in enumerate(texts) if _is_number(t.rstrip("*"))), len(texts))
        prefix = [t for t in texts[:first_num] if not re.fullmatch(r"\d{1,2}[.'’]?", t)]
        if len(texts) - first_num < 6 or _find_district(prefix):
            continue
        best = None
        for j, (y_j, toks_j) in enumerate(rows):
            texts_j = [t for t, _ in toks_j]
            if j == i or j in used or abs(y_j - y) > merge_tol or not texts_j:
                continue
            if not any(_is_number(t) for t in texts_j) and _find_district(texts_j):
                if best is None or abs(y_j - y) < abs(rows[best][0] - y):
                    best = j
        if best is not None:
            used.add(best)
            name = _find_district([t for t, _ in rows[best][1]])
            rows[i] = (y, [(name, 0.0)] + toks[first_num:])
    return [toks for j, (_, toks) in enumerate(rows) if j not in used]


def page_lines(page) -> list[str]:
    return [" ".join(t for t, _ in row) for row in page_rows(page)]


def _undouble(token: str) -> str:
    """'KKAANNDDYY' -> 'KANDY' (fake-bold text drawn twice with a visible offset)."""
    if len(token) >= 4 and len(token) % 2 == 0 and all(token[i] == token[i + 1] for i in range(0, len(token), 2)):
        return token[::2]
    return token


def _find_district(name_tokens: list[str]) -> str | None:
    cleaned = [re.sub(r"^\d{1,4}\s*[.'’]*", "", t) for t in name_tokens]
    cleaned = [_undouble(t) for t in cleaned if t]
    for n in (1, 2, 3):
        if len(cleaned) >= n:
            d = normalise_district(" ".join(cleaned[-n:]))
            if d:
                return d
    return None


def split_row(row: list[Token]) -> tuple[str, list[Token]] | None:
    """Split a row into (district, numeric tokens), or None if it is not a district row."""
    texts = [t for t, _ in row]
    k = 0
    while k < len(texts) and re.fullmatch(r"\d{1,2}[.'’]?", texts[k]) and k + 1 < len(texts) \
            and not _is_number(texts[k + 1]):
        k += 1
    texts, row = texts[k:], row[k:]
    first_num = next((i for i, t in enumerate(texts) if _is_number(t.rstrip("*"))), None)
    if not first_num:
        return None
    district = _find_district([t.replace("*", "") for t in texts[:first_num]])
    nums = [(t.rstrip("*"), x) for t, x in row[first_num:] if t.strip("*")]
    if district is None or not all(_is_number(t) for t, _ in nums):
        return None
    return district, nums


def parse_row(line: str) -> tuple[str, list[float]] | None:
    """Text-only version of split_row, used in tests."""
    parsed = split_row([(t, 0.0) for t in line.split()])
    if parsed is None:
        return None
    district, nums = parsed
    return district, [parse_number(t) for t, _ in nums]


def align_to_columns(nums: list[Token], anchors: list[float], tol: float = 12.0) -> list[float] | None:
    """Place tokens of a short row into columns by their right edge; blank cells become 0."""
    out: list[float | None] = [None] * len(anchors)
    for text, x in nums:
        j = min(range(len(anchors)), key=lambda k: abs(anchors[k] - x))
        if abs(anchors[j] - x) > tol or out[j] is not None:
            return None
        out[j] = parse_number(text)
    return [0.0 if v is None else v for v in out]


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
    if r["nett_harv_all"] > r["harv_all"] * 1.02 + 5:
        problems.append("nett harvested exceeds gross harvested")
    expected_prod = r["nett_harv_all"] * r["yield_all"] / 1000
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
        page_tables = [page_rows(p) for p in pdf.pages]
        first_text = (pdf.pages[0].extract_text() or "") if pdf.pages else ""
    full = "\n".join(" ".join(t for t, _ in r) for tbl in page_tables for r in tbl)
    season, source = detect_season(first_text, path.name)
    meta = {"source_file": path.name, "season_source": source}

    if re.search(r"\bacres?\b|bushels?", full, re.IGNORECASE) and not re.search(r"hectare", full, re.IGNORECASE):
        review.append({**meta, "line": "", "problem": "imperial units, skipped"})
        return rows, review
    if season is None:
        review.append({**meta, "line": "", "problem": "season not found"})
        return rows, review

    seen = set()
    for table in page_tables:
        parsed_rows = [p for p in (split_row(r) for r in table) if p]
        complete = [nums for _, nums in parsed_rows if len(nums) == len(WIDE_COLUMNS)]
        anchors = [float(pd.Series([n[k][1] for n in complete]).median()) for k in range(len(WIDE_COLUMNS))] \
            if complete else []
        for district, tokens in parsed_rows:
            line = district + " " + " ".join(t for t, _ in tokens)
            base = {**meta, "season": season.name, "cult_year": season.cult_year, "district": district}
            aligned = False
            if len(tokens) == len(WIDE_COLUMNS):
                nums = [parse_number(t) for t, _ in tokens]
            elif anchors and len(tokens) < len(WIDE_COLUMNS):
                nums = align_to_columns(tokens, anchors)
                aligned = nums is not None
            else:
                nums = None
            if nums is None:
                review.append({**base, "line": line, "problem": f"{len(tokens)} numbers, could not align to columns"})
                continue
            if not any(nums):
                continue
            if district in seen:
                review.append({**base, "line": line, "problem": "duplicate district in file"})
                continue
            record = {**base, **dict(zip(WIDE_COLUMNS, nums)), "column_aligned": aligned}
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
    cols = ["cult_year", "season", "season_label", "season_order", "district", "scheme",
            "sown_ha", "harvested_ha", "avg_yield_kg_ha", "source_file"]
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
